//! Transport-agnostic execution engine for CGRM's 4-primitive contract in pure f64.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::clock::Instant;
use crate::data::{self, add_note, DataList, Notes, Record, TestArg};
use crate::dsl::{parse_dsl_program, DslExpr, DslStatement};
use crate::dual::{DualNumber, Uncertainty as Uncertain};
use crate::laws::{self, Fitted, Law, Line, Symbol};
use crate::model::{
    dot_slice, mat_t_vec_mul, mat_vec_mul, normalize_vec, round4, round6, vec_norm, wedge_norm,
    CgrmModel,
};
use crate::schema::{
    normalize_identifier, strip_accents, undefined_variable_hint, validate_command, AssertObject,
    AstExpr, CgrmCommand, CgrmError, Uncertainty, MAX_LIST,
};
use crate::science::{
    codata_sigmas, compute_molar_mass_kg_per_mol, dims_add, dims_neg, dims_scale, dims_sqrt,
    dims_sub, format_dims, lookup_codata, molar_mass_note, parse_unit, Dims, UnitSpec, GAUSS_LEGENDRE_16,
    ZERO_DIMS,
};
use crate::spread::{Curve, Effort};

/// `solve`: stop when the Newton step is this small relative to x.
const SOLVE_REL_TOL: f64 = 1e-13;
const SOLVE_STALL_TOL: f64 = 6e-8;
const SOLVE_MAX_ITERATIONS: usize = 256;

/// `integrate`: starting panels, how closely a panel must match its halves, and the refinement limit.
const INTEGRATE_PANELS: usize = 8;
const INTEGRATE_PANEL_TOL: f64 = 1e-11;
const INTEGRATE_TOTAL_TOL: f64 = 1e-9;
const INTEGRATE_MAX_SPLITS: usize = 512;
const INTEGRATE_UNSEEN_TOL: f64 = 1e-7;
const ZERO_INTEGRAND_NOTE: &str = "WARNING: the integrand is 0 at every point where it was evaluated; if it has a \
     narrow peak, split the integral around it";

const DIMENSIONLESS_HINT: &str =
    "Divide by a matching reference unit or convert angles to rad/deg before applying transcendental functions.";
/// Kelvin and 273.15 mean a conversion that the engine has already made.
fn same_dimensions_hint(a: (f64, Dims), b: (f64, Dims)) -> &'static str {
    let converted = |(_, dims): (f64, Dims), (number, other): (f64, Dims)| {
        format_dims(dims) == "K" && other == ZERO_DIMS && number.abs().round() == 273.0
    };
    if converted(a, b) || converted(b, a) {
        "A temperature declared in degC is already in K, so leave 273.15 out."
    } else {
        "Convert both operands to matching SI dimensions before adding or subtracting."
    }
}

const POWER_HINT: &str = "^ is bitwise XOR. Write ** for a power, as in x**2.";
const XOR_NOTE: &str = "WARNING: ^ is bitwise XOR here, so 3^2 is 1. Write ** for a power";

/// Node evaluations of an uncertainty that take as long as one step.
const WORK_PER_STEP: usize = 20;

const NONLINEAR_NOTE: &str = "The formula bends within the err of its inputs, so err_rss comes from recalculating it over \
     their range (normal, independent errors)";
const NONLINEAR_FIELD: &str = "; 'nonlinear' has the mean and the interval that holds 95% of the results";
const HEAVY_NOTE: &str = "WARNING: within the err of its inputs the result can be extreme, as when dividing by nearly zero, \
     so a standard deviation means little; err_rss is half of the interval that holds 68% of the results";
const UNCHECKED_NOTE: &str =
    "This calculation is too long to check its err_rss, which is first-order and can be wrong if the formula bends";
const NO_ERR_HINT: &str = "Declare the inputs without err to get the value alone, or give smaller errs.";
const CLOSE_CALL_NOTE: &str =
    "WARNING: the numbers compared differ by less than twice their err, so the measurements do not settle this comparison";

#[derive(Debug, Clone)]
struct Multivector {
    scalar: f64,
    bivector_norm: f64,
    reversed: bool,
}

impl Multivector {
    fn to_json(&self) -> Result<Value, CgrmError> {
        let angle_deg = self.bivector_norm.atan2(self.scalar).to_degrees();
        if !self.scalar.is_finite() || !self.bivector_norm.is_finite() || !angle_deg.is_finite() {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                "Evaluation produced a non-finite multivector result.",
                None,
            ));
        }
        Ok(json!({
            "scalar": self.scalar,
            "bivector_norm": self.bivector_norm,
            "angle_deg": round6(angle_deg),
            "reversed": self.reversed
        }))
    }
}

#[derive(Debug, Clone)]
enum EvalValue {
    Scalar(f64, Dims),
    Dual(DualNumber, Dims),
    Bool(bool),
    Vector(Vec<f64>),
    Multivector(Multivector),
    List(DataList),
    Record(Record),
}

/// How many numbers a value holds, derivatives included: the steps that computing it costs.
fn size(value: &EvalValue) -> usize {
    match value {
        EvalValue::Dual(d, _) => 1 + d.partials.len(),
        EvalValue::List(list) => list.items.iter().map(|d| 1 + d.partials.len()).sum(),
        EvalValue::Record(record) => record.fields.iter().map(|f| 1 + f.value.partials.len()).sum(),
        EvalValue::Vector(v) => v.len(),
        _ => 1,
    }
}

/// Operators that work on a list value by value, besides DUAL_FUNCS.
const LISTWISE_UNARY: &[&str] = &["neg", "abs", "inv", "sqrt", "sin", "cos", "tan", "exp", "log", "log10"];
const LISTWISE_BINARY: &[&str] = &["add", "sub", "mul", "div", "pow", "atan2"];

fn to_u32(val: &EvalValue, op: &str) -> Result<u32, CgrmError> {
    let power = (op == "bit_xor").then(|| POWER_HINT.to_string());
    let EvalValue::Scalar(x, dims) = val else {
        return Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("Bitwise operator '{op}' requires an unsigned 32-bit integer operand."),
            power,
        ));
    };
    if *dims != ZERO_DIMS {
        return Err(CgrmError::new(
            "ERR_DIMENSION_MISMATCH",
            format!("Bitwise operator '{op}' requires a dimensionless u32 operand, got [{}].", format_dims(*dims)),
            power,
        ));
    }
    if !x.is_finite() || x.trunc() != *x || *x < 0.0 || *x > (u32::MAX as f64) {
        return Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("Bitwise operator '{op}' requires an integer in [0, 4294967295], got {x}."),
            power.or(Some("Pass exact unsigned 32-bit integers.".into())),
        ));
    }
    Ok(*x as u32)
}

/// A number with its SI dimensions, or an error that says what should have been a number.
fn number(v: &EvalValue, what: &str) -> Result<(DualNumber, Dims), CgrmError> {
    lift_dual(v).ok_or_else(|| CgrmError::new("ERR_DOMAIN", format!("{what} must be a number."), None))
}

fn from_dual(d: DualNumber, dims: Dims) -> EvalValue {
    if d.uncertain() {
        EvalValue::Dual(d, dims)
    } else {
        EvalValue::Scalar(d.val, dims)
    }
}

fn reject_record(operands: &[&EvalValue]) -> Result<(), CgrmError> {
    if operands.iter().any(|v| matches!(v, EvalValue::Record(_))) {
        return Err(CgrmError::new(
            "ERR_DOMAIN",
            "A fit or a test has several results.",
            Some("Assign it and use the one you need: f = fit_line(x, y); f_slope.".into()),
        ));
    }
    Ok(())
}

fn unit_mismatch(message: String) -> CgrmError {
    CgrmError::new("ERR_DIMENSION_MISMATCH", message, None)
}

/// At most two significant digits, for a percentage from 0.1 to 80.
fn two_digits(x: f64) -> String {
    if x >= 9.95 {
        return format!("{x:.0}");
    }
    let decimals = if x < 0.995 { 2 } else { 1 };
    format!("{x:.decimals$}").trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Where to split an integral that missed something next to its ends or to 0, as `exp(-x**2)` up to 1e6 does.
///
/// The polynomial that a panel integrates is compared with the integrand at points closer and closer to each place.
/// `size` is the integral of the magnitude.
fn unseen_points(f: &dyn Fn(f64) -> f64, lower: f64, upper: f64, panels: &[(f64, f64)], size: f64) -> Vec<f64> {
    let nodes = GAUSS_LEGENDRE_16.map(|(x, _)| x);
    // Weights of the polynomial through the points of a panel.
    let barycentric = nodes.map(|x| 1.0 / nodes.iter().filter(|other| **other != x).map(|other| x - other).product::<f64>());
    let width = (upper - lower).abs();
    let (low, high) = (lower.min(upper), lower.max(upper));
    let mut places = vec![(low, 1.0), (high, -1.0)];
    if low < 0.0 && 0.0 < high {
        places.extend([(0.0, 1.0), (0.0, -1.0)]);
    }
    let mut known: HashMap<usize, [f64; 16]> = HashMap::new();
    let mut out = Vec::new();
    for (place, side) in places {
        let near: Vec<f64> = (1..14).map(|k| width * 10f64.powi(-k)).collect();
        let mut found = false;
        for distance in &near[3..] {
            let at = place + side * distance;
            let Some(held) = panels.iter().position(|(lo, hi)| lo.min(*hi) < at && at < lo.max(*hi)) else { continue };
            let (lo, hi) = panels[held];
            if (hi - lo).abs() < 100.0 * distance {
                continue;
            }
            let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            let values = known.entry(held).or_insert_with(|| nodes.map(|x| f(mid + half * x)));
            let t = (at - mid) / half;
            let (mut top, mut bottom) = (0.0, 0.0);
            for ((x, w), y) in nodes.iter().zip(&barycentric).zip(values.iter()) {
                let weight = if t != *x { w / (t - x) } else { f64::INFINITY };
                top += weight * y;
                bottom += weight;
            }
            let miss = (f(at) - top / bottom).abs() * distance;
            found |= miss > INTEGRATE_UNSEEN_TOL * size && miss.is_finite();
        }
        if found {
            out.push(place);
            out.extend(near.iter().map(|distance| place + side * distance).filter(|p| (low..=high).contains(p)));
        }
    }
    out
}

/// Up to six digits, as Python writes them with `:.6g`.
fn short(x: f64) -> String {
    let exponent = if x == 0.0 { 0 } else { x.abs().log10().floor() as i32 };
    if (-5..6).contains(&exponent) {
        let text = format!("{x:.*}", (5 - exponent).max(0) as usize);
        return if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').into() } else { text };
    }
    format!("{x:.5e}")
}

/// The integral as a weighted sum of the integrand, at points that move with uncertain bounds.
fn integral_curve(
    integrand: &dyn Fn(DualNumber) -> Result<DualNumber, CgrmError>,
    lower: &DualNumber,
    upper: &DualNumber,
    panels: &[(f64, f64)],
) -> Result<Option<Arc<Curve>>, CgrmError> {
    let failed = |m: String| CgrmError::new("ERR_DOMAIN", m, None);
    let width = upper.val - lower.val;
    let moving = lower.uncertain() || upper.uncertain();
    let reach = upper.sub(lower).map_err(failed)?;
    // Panels of the interval, or of 0 to 1 if the bounds move.
    let panels: Vec<(f64, f64)> = match moving {
        false => panels.to_vec(),
        true if width == 0.0 => vec![(0.0, 1.0)],
        true => panels.iter().map(|(lo, hi)| ((lo - lower.val) / width, (hi - lower.val) / width)).collect(),
    };
    let (mut weights, mut values) = (Vec::new(), Vec::new());
    for (lo, hi) in panels {
        for (xi, wi) in GAUSS_LEGENDRE_16 {
            let at = 0.5 * (lo + hi) + 0.5 * (hi - lo) * xi;
            weights.push(0.5 * (hi - lo) * wi);
            values.push(integrand(if moving {
                reach.scale(at, reach.val * at, "integrate").and_then(|d| lower.add(&d)).map_err(failed)?
            } else {
                DualNumber::constant(at)
            })?);
        }
    }
    let mean = crate::stats::sum(weights.iter().zip(&values).map(|(w, y)| w * y.val));
    let mean = DualNumber::combine(mean, weights.into_iter().zip(&values), "integrate").map_err(failed)?;
    Ok(if moving { reach.mul(&mean).map_err(failed)?.curve } else { mean.curve })
}

fn is_bitwise_op(op: &str) -> bool {
    matches!(op, "bit_not" | "bit_xor" | "bit_and" | "bit_or" | "rotr32" | "add_mod32")
}

fn is_bitwise_ast(node: &AstExpr) -> bool {
    match node {
        AstExpr::Un { op, .. } | AstExpr::Bin { op, .. } => is_bitwise_op(op),
        _ => false,
    }
}

fn is_bitwise_dsl(node: &DslExpr) -> bool {
    match node {
        DslExpr::Ast(a) => is_bitwise_ast(a),
        DslExpr::Un { op, .. } | DslExpr::Bin { op, .. } => is_bitwise_op(op),
        _ => false,
    }
}

/// Functions of one dimensionless number, computed by `DualNumber::function` with or without uncertainty.
const DUAL_FUNCS: &[&str] = &[
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "gamma", "erf", "erfc",
];

/// Unit to report for a result; an inverse trigonometric function returns radians.
fn unit_label(op: Option<&str>, dims: Dims) -> Option<String> {
    if dims != ZERO_DIMS {
        return Some(format_dims(dims));
    }
    matches!(op, Some("asin" | "acos" | "atan" | "atan2")).then(|| "rad".to_string())
}

fn ast_op(node: &AstExpr) -> Option<&str> {
    match node {
        AstExpr::Un { op, .. } | AstExpr::Bin { op, .. } => Some(op),
        _ => None,
    }
}

fn dsl_op(node: &DslExpr) -> Option<&str> {
    match node {
        DslExpr::Ast(a) => ast_op(a),
        DslExpr::Un { op, .. } | DslExpr::Bin { op, .. } => Some(op),
        // Its result is an angle, as that of an inverse sine.
        DslExpr::Law { name, args } if laws::gives_angle(name, args) => Some("asin"),
        _ => None,
    }
}

fn err_resp(err: &CgrmError) -> Value {
    json!({
        "ok": false,
        "code": err.code,
        "error": err.to_llm_str()
    })
}

/// Turn a failed scalar assertion or binding into an error.
fn check_stored(res: Value) -> Result<Value, CgrmError> {
    if res["ok"].as_bool().unwrap_or(false) {
        return Ok(res);
    }
    Err(CgrmError::new(
        res["code"].as_str().unwrap_or("ERR_DOMAIN"),
        res["message"].as_str().unwrap_or("Scalar error"),
        res["hint"].as_str().map(|x| x.to_string()),
    ))
}

/// View a number as a dual number with its SI dimensions; `None` for anything that is not a number.
fn lift_dual(v: &EvalValue) -> Option<(DualNumber, Dims)> {
    match v {
        EvalValue::Dual(d, dm) => Some((d.clone(), *dm)),
        EvalValue::Scalar(x, dm) => Some((DualNumber::constant(*x), *dm)),
        _ => None,
    }
}

fn law_unit(unit: &str) -> Result<UnitSpec, CgrmError> {
    parse_unit(unit).map_err(unit_mismatch)
}

/// The value of a symbol, once its unit is checked. An angle in degrees that lost its unit is a silent error, so it is
/// refused. A plain 0 takes the unit of its symbol, except for a temperature, because 0 of any other unit is the same.
fn law_value(law: &Law, sym: &Symbol, value: EvalValue) -> Result<EvalValue, CgrmError> {
    let (numbers, dims) = match &value {
        EvalValue::List(list) => (list.values(), list.dims),
        single => {
            let (single, dims) = number(single, &format!("{} in law({})", sym.s, law.name))?;
            (vec![single.val], dims)
        }
    };
    if sym.unit == "any" {
        return Ok(value);
    }
    let wanted = law_unit(&sym.unit)?.dims;
    if sym.unit != "K" && matches!(value, EvalValue::Scalar(x, dims) if x == 0.0 && dims == ZERO_DIMS) {
        return Ok(EvalValue::Scalar(0.0, wanted));
    }
    let what = format!("In {}, {}", law.name, sym.s);
    if dims != wanted {
        let got = if dims == ZERO_DIMS { "a plain number".to_string() } else { format!("[{}]", format_dims(dims)) };
        let unit = if wanted == ZERO_DIMS { "has no unit".to_string() } else { format!("is in {}", sym.unit) };
        return Err(CgrmError::new(
            "ERR_DIMENSION_MISMATCH",
            format!("{what} ({}) {unit}, and the value given is {got}.", sym.meaning),
            Some(format!(
                "Declare the value with assert and its unit, or check which symbol it belongs to.{}",
                laws::hints([sym].into_iter())
            )),
        ));
    }
    if sym.unit == "rad" && numbers.iter().any(|x| x.abs() > std::f64::consts::FRAC_PI_2 + 1e-9) {
        return Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("{what} is an angle of at most 90 deg, and the value given is larger."),
            Some("Declare an angle in degrees with assert and \"unit\":\"deg\".".into()),
        ));
    }
    Ok(value)
}

pub struct CgrmEngine {
    pub model: CgrmModel,
    /// What the results of the current eval assume.
    notes: Mutex<Notes>,
    /// Above zero while `solve` or `integrate` try values that no result keeps.
    drafts: AtomicU64,
    /// Steps left before `ERR_LIMIT`; unlimited unless `limit_steps` is called.
    steps_left: AtomicU64,
}

impl CgrmEngine {
    pub fn new(model: CgrmModel) -> Self {
        Self { model, notes: Mutex::new(Notes::new()), drafts: AtomicU64::new(0), steps_left: AtomicU64::new(u64::MAX) }
    }

    /// Bound the work of all later commands together, for input from strangers.
    ///
    /// Each nested `integrate` multiplies the work by at least 384, so a short line can run for years.
    pub fn limit_steps(&mut self, steps: u64) {
        self.steps_left.store(steps, Relaxed);
    }

    /// Take the steps for this many node evaluations of an uncertainty if they are left. Without them it stays
    /// first-order, which a note says, so the calculation itself goes on.
    fn has_steps_for(&self, work: usize) -> bool {
        let left = self.steps_left.load(Relaxed).checked_sub((work / WORK_PER_STEP) as u64);
        left.map(|left| self.steps_left.store(left, Relaxed)).is_some()
    }

    fn spend_steps(&self, steps: usize) -> Result<(), CgrmError> {
        let left = self.steps_left.load(Relaxed).checked_sub(steps as u64);
        self.steps_left.store(left.unwrap_or(0), Relaxed);
        if left.is_some() {
            return Ok(());
        }
        Err(CgrmError::new(
            "ERR_LIMIT",
            "The calculation needs more steps than this server allows.",
            Some("Use fewer nested integrals, a smaller 'repeat' or less data, or run it in the CGRM program.".into()),
        ))
    }

    /// Names and uncertainties in memory, which binding a result or starting a fit goes through.
    fn names_in_memory(&self) -> usize {
        let m = &self.model;
        m.scalar_store.len() + m.list_store.len() + m.retired_err_store.len() + m.source_err_store.len()
    }

    /// Resolve a concept (case-insensitive) or, failing that, a numeric variable (case-sensitive).
    fn resolve_entity(&self, name: &str) -> Option<String> {
        if let Some(w) = self.model.resolve_word(name) {
            return Some(w);
        }
        let low = normalize_identifier(name).to_lowercase();
        if self.model.axioms_index.contains_key(&low) {
            return Some(low);
        }
        let low_no = strip_accents(&low);
        for k in self.model.axioms_index.keys() {
            if strip_accents(k) == low_no {
                return Some(k.clone());
            }
        }
        self.model.resolve_scalar_key(name).or_else(|| self.model.resolve_list_key(name))
    }

    fn canonical_relation(&mut self, rel: &str) -> String {
        if self.model.rotors.contains_key(rel) {
            return rel.to_string();
        }
        let low = rel.to_lowercase();
        for known in self.model.known_relations() {
            if known.to_lowercase() == low {
                return known;
            }
        }
        rel.to_string()
    }

    pub fn execute_json(&mut self, raw_json: &str) -> Value {
        let mut known_entities: HashSet<String> = self.model.vocab.iter().cloned().collect();
        for k in self.model.axioms_index.keys() {
            known_entities.insert(k.clone());
        }
        let scalar_vars: HashSet<String> =
            self.model.scalar_store.keys().chain(self.model.list_store.keys()).cloned().collect();
        let known_rels = self.model.known_relations();

        let cmd = match validate_command(
            raw_json,
            &known_entities,
            &known_rels,
            &scalar_vars,
            |tok| self.resolve_entity(tok),
        ) {
            Ok(c) => c,
            Err(e) => return err_resp(&e),
        };
        self.execute(cmd)
    }

    pub fn execute(&mut self, cmd: CgrmCommand) -> Value {
        match cmd {
            CgrmCommand::Assert { s, r, o, w, err, unit } => {
                self.exec_assert(&s, &r, o, w, err, unit.as_deref())
            }
            CgrmCommand::Query { s, r, o, top_k } => self.exec_query(&s, &r, &o, top_k),
            CgrmCommand::Eval {
                expr,
                code,
                trace,
                bind,
                repeat,
            } => self.exec_eval(expr.as_ref(), code.as_deref(), trace, bind.as_deref(), repeat),
            CgrmCommand::State { action } => self.exec_state(&action),
        }
    }

    fn exec_assert(
        &mut self,
        s: &str,
        r: &str,
        o: AssertObject,
        w: f64,
        err: Option<Uncertainty>,
        unit: Option<&str>,
    ) -> Value {
        match o {
            AssertObject::List(values) => {
                let errs = match err {
                    None => Vec::new(),
                    Some(Uncertainty::One(e)) => vec![e; values.len()],
                    Some(Uncertainty::Each(list)) => list,
                };
                check_stored(self.model.assert_list(s, r, &values, &errs, unit)).unwrap_or_else(|e| err_resp(&e))
            }
            AssertObject::Scalar(v) => {
                let err = match err {
                    Some(Uncertainty::One(e)) => Some(e),
                    _ => None, // a list of errs was rejected by the validator
                };
                check_stored(self.model.assert_scalar(s, r, v, err, unit, None)).unwrap_or_else(|e| err_resp(&e))
            }
            AssertObject::Entity(ent) => {
                let rel = self.canonical_relation(r);
                let res = self.model.assert_relation_64(s, &rel, &ent, w);
                if !res["ok"].as_bool().unwrap_or(false) {
                    let e = CgrmError::new(
                        res["code"].as_str().unwrap_or("ERR_CONTRADICTION"),
                        res["message"].as_str().unwrap_or("Relation error"),
                        res["hint"].as_str().map(|x| x.to_string()),
                    );
                    return err_resp(&e);
                }
                res
            }
        }
    }

    fn exec_query(&mut self, s_raw: &str, r_raw: &str, o_raw: &str, top_k: usize) -> Value {
        let t0 = Instant::now();
        let s = if s_raw == "?" {
            "?".to_string()
        } else {
            self.resolve_entity(s_raw)
                .unwrap_or_else(|| s_raw.to_lowercase())
        };
        let r = if r_raw == "?" {
            "?".to_string()
        } else {
            self.canonical_relation(r_raw)
        };
        let o = if o_raw == "?" {
            "?".to_string()
        } else {
            self.resolve_entity(o_raw)
                .unwrap_or_else(|| o_raw.to_lowercase())
        };

        let mut candidates: Vec<(f64, Value)> = Vec::new();
        let mut seen: HashSet<(String, String, String)> = HashSet::new();

        let mut add = |ms: String, mr: String, mo_val: Value, score: f64, source: &str| {
            let key = (ms.clone(), mr.clone(), mo_val.to_string());
            if seen.insert(key) {
                candidates.push((
                    score,
                    json!({
                        "s": ms,
                        "r": mr,
                        "o": mo_val,
                        "score": round6(score),
                        "source": source
                    }),
                ));
            }
        };

        // A) Scalar store matches
        let scalar_key = self.model.resolve_scalar_key(s_raw);
        for (sc_ent, (sc_rel, sc_val)) in &self.model.scalar_store {
            if (s == "?" || scalar_key.as_ref() == Some(sc_ent))
                && (r == "?" || r.eq_ignore_ascii_case(sc_rel))
                && o == "?"
            {
                add(sc_ent.clone(), sc_rel.clone(), json!(sc_val), 1.0, "scalar");
            }
        }

        let list_key = self.model.resolve_list_key(s_raw);
        for (name, (rel, list)) in &self.model.list_store {
            if (s == "?" || list_key.as_ref() == Some(name)) && (r == "?" || r.eq_ignore_ascii_case(rel)) && o == "?" {
                let summary = format!("list of {} values", list.items.len());
                add(name.clone(), rel.clone(), json!(summary), 1.0, "list");
            }
        }

        // B) Exact axioms_index matches
        if s != "?" {
            if let Some(edges) = self.model.axioms_index.get(&s) {
                for (ax_r, ax_o) in edges {
                    if (r == "?" || ax_r.eq_ignore_ascii_case(&r)) && (o == "?" || *ax_o == o) {
                        add(s.clone(), ax_r.clone(), json!(ax_o), 1.0, "axiom");
                    }
                }
            }
        } else {
            for (ax_s, edges) in &self.model.axioms_index {
                for (ax_r, ax_o) in edges {
                    if (r == "?" || ax_r.eq_ignore_ascii_case(&r)) && (o == "?" || *ax_o == o) {
                        add(ax_s.clone(), ax_r.clone(), json!(ax_o), 1.0, "axiom");
                    }
                }
            }
        }

        // C) Sherman-Morrison float64 recall
        if s != "?" && r != "?" && o == "?" {
            for (word, sim) in self.model.recall_64(&s, &r, top_k) {
                add(s.clone(), r.clone(), json!(word), sim, "sherman_morrison");
            }
        }

        // D) Clifford SO(d) rotor projections (single-wildcard)
        let wildcards = [&s, &r, &o].iter().filter(|x| x.as_str() == "?").count();
        if wildcards == 1 {
            if o == "?" {
                if let (Some(rot), Some(u)) = (self.model.rotors.get(&r), self.model.vec_slice(&s))
                {
                    let proj = mat_vec_mul(rot, u, self.model.dim);
                    for (word, sim) in self.model.decode_vec_64(&proj, Some(&s), top_k) {
                        add(s.clone(), r.clone(), json!(word), sim, "rotor");
                    }
                }
            } else if s == "?" {
                if let (Some(rot), Some(v)) = (self.model.rotors.get(&r), self.model.vec_slice(&o))
                {
                    let proj = mat_t_vec_mul(rot, v, self.model.dim);
                    for (word, sim) in self.model.decode_vec_64(&proj, Some(&o), top_k) {
                        add(word, r.clone(), json!(o), sim, "rotor");
                    }
                }
            } else if r == "?" {
                if let (Some(u), Some(v)) = (self.model.vec_slice(&s), self.model.vec_slice(&o)) {
                    let mut v_norm = v.to_vec();
                    normalize_vec(&mut v_norm);
                    for (rot_name, rot_mat) in &self.model.rotors {
                        let mut proj = mat_vec_mul(rot_mat, u, self.model.dim);
                        normalize_vec(&mut proj);
                        let sim = dot_slice(&proj, &v_norm);
                        if sim > 0.35 {
                            add(s.clone(), rot_name.clone(), json!(o), sim, "rotor");
                        }
                    }
                }
            }
        }

        candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let matches: Vec<Value> = candidates.into_iter().take(top_k).map(|(_, v)| v).collect();

        json!({
            "ok": true,
            "query": [s, r, o],
            "matches": matches,
            "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
        })
    }

    fn merged_sigmas(&self) -> HashMap<String, f64> {
        let mut sigmas: HashMap<String, f64> = codata_sigmas()
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        for (k, v) in self
            .model
            .scalar_err_store
            .iter()
            .chain(&self.model.retired_err_store)
            .chain(&self.model.source_err_store)
        {
            sigmas.insert(k.clone(), *v);
        }
        sigmas
    }

    /// The uncertainty of a result, with notes on how far it can be trusted.
    /// `points` is the length of the list that the value belongs to, if any.
    fn uncertainty(
        &self,
        value: &DualNumber,
        sigmas: &HashMap<String, f64>,
        points: Option<usize>,
    ) -> Result<Uncertain, CgrmError> {
        let allow = |work: usize| self.has_steps_for(work);
        let found = value.uncertainty(sigmas, &Effort { results: points.unwrap_or(1), allow: &allow }).map_err(|m| {
            let message = format!("{}{}.", m[..1].to_uppercase(), &m[1..]);
            CgrmError::new("ERR_DOMAIN", message, Some(NO_ERR_HINT.into()))
        })?;
        self.with_notes(|notes| {
            if found.unchecked {
                add_note(notes, UNCHECKED_NOTE.into());
            }
            if let Some(spread) = &found.spread {
                let field = if points.is_none() { NONLINEAR_FIELD } else { "" };
                add_note(notes, if spread.heavy { HEAVY_NOTE.into() } else { format!("{NONLINEAR_NOTE}{field}") });
                if spread.undefined >= 0.001 {
                    let share = two_digits(100.0 * spread.undefined);
                    let note = format!(
                        "WARNING: the formula has no result for {share}% of the range that the err of its inputs covers; \
                         err_rss leaves that part out"
                    );
                    add_note(notes, note);
                }
            }
        });
        Ok(found)
    }

    /// A value with its err, and the fields that say what kind of err it is.
    fn quantity_json(&self, value: &DualNumber, sigmas: &HashMap<String, f64>) -> Result<Value, CgrmError> {
        let found = self.uncertainty(value, sigmas, None)?;
        let mut out = json!({ "value": value.val, "err_rss": found.err_rss });
        if let Some(spread) = &found.spread {
            out["nonlinear"] = spread.to_json();
        }
        Ok(out)
    }

    /// The fields of a fit or test under the names given: a bare number, or its value with unit and uncertainty.
    fn fields_json(&self, record: &Record, names: &[String]) -> Result<serde_json::Map<String, Value>, CgrmError> {
        let mut sigmas = self.merged_sigmas();
        sigmas.extend(record.sources.iter().map(|(k, e)| (k.clone(), *e)));
        let mut out = serde_json::Map::new();
        for (field, name) in record.fields.iter().zip(names) {
            let mut entry = if field.measured {
                self.quantity_json(&field.value, &sigmas)?
            } else {
                json!({ "value": field.value.val })
            };
            if field.dims != ZERO_DIMS {
                entry["unit"] = json!(format_dims(field.dims));
            }
            let bare = !field.measured && field.dims == ZERO_DIMS;
            out.insert(name.clone(), if bare { json!(field.value.val) } else { entry });
        }
        Ok(out)
    }

    fn record_json(&self, record: &Record) -> Result<Value, CgrmError> {
        let names: Vec<String> = record.fields.iter().map(|f| f.name.clone()).collect();
        let mut out = Value::Object(self.fields_json(record, &names)?);
        out["ok"] = json!(true);
        out["kind"] = json!(record.kind);
        Ok(out)
    }

    fn list_json(&self, list: &DataList, op: Option<&str>) -> Result<Value, CgrmError> {
        let mut out = json!({ "ok": true, "kind": "list", "n": list.items.len(), "value": list.values() });
        if list.items.iter().any(|p| p.uncertain()) {
            let sigmas = self.merged_sigmas();
            let mut errs = Vec::with_capacity(list.items.len());
            for (i, p) in list.items.iter().enumerate() {
                let found = self.uncertainty(p, &sigmas, Some(list.items.len())).map_err(|mut e| {
                    e.message.push_str(&format!(" (value {i} of the list)"));
                    e
                })?;
                errs.push(found.err_rss);
            }
            out["err_rss"] = json!(errs);
        }
        if let Some(unit) = unit_label(op, list.dims) {
            out["unit"] = json!(unit);
        }
        Ok(out)
    }

    /// Say when a comparison is decided by less than the uncertainty of the numbers compared.
    fn note_close_call(&self, a: &EvalValue, b: &EvalValue) {
        let (Some((a, _)), Some((b, _))) = (lift_dual(a), lift_dual(b)) else { return };
        let Ok(gap) = a.sub(&b) else { return };
        if !gap.uncertain() {
            return;
        }
        let allow = |work: usize| self.has_steps_for(work);
        let effort = Effort { results: MAX_LIST, allow: &allow };
        let err = gap.uncertainty(&self.merged_sigmas(), &effort).map_or(f64::INFINITY, |found| found.err_rss);
        if gap.val.abs() < 2.0 * err {
            self.with_notes(|notes| add_note(notes, CLOSE_CALL_NOTE.into()));
        }
    }

    fn with_notes<T>(&self, action: impl FnOnce(&mut Notes) -> T) -> T {
        action(&mut self.notes.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    fn exec_eval(
        &mut self,
        expr: Option<&AstExpr>,
        code: Option<&str>,
        trace: bool,
        bind: Option<&str>,
        repeat: usize,
    ) -> Value {
        self.with_notes(|notes| notes.clear());
        let mut out = self.run_eval(expr, code, trace, bind, repeat);
        let notes = self.with_notes(std::mem::take);
        if out["ok"] == true && !notes.is_empty() {
            out["notes"] = json!(notes);
        }
        out
    }

    fn run_eval(
        &mut self,
        expr: Option<&AstExpr>,
        code: Option<&str>,
        trace: bool,
        bind: Option<&str>,
        repeat: usize,
    ) -> Value {
        let t0 = Instant::now();
        let mut trace_log: Option<Vec<Value>> = if trace { Some(Vec::new()) } else { None };
        if let Some(src) = code {
            return self.exec_eval_dsl(src, bind, repeat, t0, trace_log.as_mut());
        }
        let expr = expr.expect("validated either expr or code");
        let val = match self.eval_node(expr, false, trace_log.as_mut(), None) {
            Ok(v) => v,
            Err(e) => return err_resp(&e),
        };
        let dt_ms = round4(t0.elapsed().as_secs_f64() * 1000.0);

        let mut out = match val {
            EvalValue::List(list) => {
                let mut obj = match self.list_json(&list, ast_op(expr)) {
                    Ok(obj) => obj,
                    Err(e) => return err_resp(&e),
                };
                if let Some(bname) = bind {
                    match check_stored(self.model.bind_list(bname, list)) {
                        Ok(bres) => obj["bound"] = bres["entity"].clone(),
                        Err(e) => return err_resp(&e),
                    }
                }
                obj["latency_ms"] = json!(dt_ms);
                obj
            }
            // Fits and tests exist only in the compact DSL.
            EvalValue::Record(record) => self.record_json(&record).unwrap_or_else(|e| err_resp(&e)),
            EvalValue::Bool(b) => {
                if bind.is_some() {
                    return err_resp(&CgrmError::new(
                        "ERR_DOMAIN",
                        "Field 'bind' only supports scalar or dual evaluation results.",
                        None,
                    ));
                }
                json!({ "ok": true, "kind": "bool", "value": b, "latency_ms": dt_ms })
            }
            EvalValue::Dual(d, dims) => {
                let found = match self.uncertainty(&d, &self.merged_sigmas(), None) {
                    Ok(found) => found,
                    Err(e) => return err_resp(&e),
                };
                let mut prop = d.to_json(&found);
                if let Some(bname) = bind {
                    match check_stored(self.model.bind_scalar(bname, d, Some(found.err_rss), dims)) {
                        Ok(bres) => prop["bound"] = bres["entity"].clone(),
                        Err(e) => return err_resp(&e),
                    }
                }
                prop["ok"] = json!(true);
                prop["kind"] = json!("dual");
                if let Some(unit) = unit_label(ast_op(expr), dims) {
                    prop["unit"] = json!(unit);
                }
                prop["latency_ms"] = json!(dt_ms);
                prop
            }
            EvalValue::Scalar(x, dims) => {
                if !x.is_finite() {
                    return err_resp(&CgrmError::new(
                        "ERR_DOMAIN",
                        "Evaluation produced a non-finite float64 result.",
                        None,
                    ));
                }
                let mut obj = json!({ "ok": true, "kind": "scalar", "value": x, "latency_ms": dt_ms });
                if let Some(unit) = unit_label(ast_op(expr), dims) {
                    obj["unit"] = json!(unit);
                }
                if let Some(bname) = bind {
                    match check_stored(self.model.bind_scalar(bname, DualNumber::constant(x), None, dims)) {
                        Ok(bres) => obj["bound"] = bres["entity"].clone(),
                        Err(e) => return err_resp(&e),
                    }
                }
                if is_bitwise_ast(expr) {
                    obj["hex"] = json!(format!("0x{:08x}", (x as u64 & 0xFFFF_FFFF) as u32));
                }
                obj
            }
            EvalValue::Multivector(mv) => {
                if bind.is_some() {
                    return err_resp(&CgrmError::new("ERR_DOMAIN", "Field 'bind' only supports scalar or dual results.", None));
                }
                match mv.to_json() {
                    Ok(v) => json!({ "ok": true, "kind": "multivector", "value": v, "latency_ms": dt_ms }),
                    Err(e) => return err_resp(&e),
                }
            }
            EvalValue::Vector(v) => {
                if bind.is_some() {
                    return err_resp(&CgrmError::new("ERR_DOMAIN", "Field 'bind' only supports scalar or dual results.", None));
                }
                if !v.iter().all(|x| x.is_finite()) {
                    return err_resp(&CgrmError::new(
                        "ERR_DOMAIN",
                        "Evaluation produced a non-finite vector result.",
                        None,
                    ));
                }
                let norm = vec_norm(&v);
                if !norm.is_finite() {
                    return err_resp(&CgrmError::new(
                        "ERR_DOMAIN",
                        "Vector norm overflowed float64.",
                        None,
                    ));
                }
                let top_k: Vec<Value> = self
                    .model
                    .decode_vec_64(&v, None, 3)
                    .into_iter()
                    .map(|(e, sim)| json!({ "entity": e, "similarity": round6(sim) }))
                    .collect();
                json!({
                    "ok": true,
                    "kind": "vector",
                    "value": { "norm": round6(norm), "top_k": top_k },
                    "latency_ms": dt_ms
                })
            }
        };
        if let Some(t) = trace_log {
            out["trace"] = Value::Array(t);
        }
        out
    }

    fn exec_eval_dsl(
        &mut self,
        src: &str,
        bind: Option<&str>,
        repeat: usize,
        t0: Instant,
        mut trace_log: Option<&mut Vec<Value>>,
    ) -> Value {
        let mut stmts = match parse_dsl_program(src) {
            Ok(s) => s,
            Err(e) => {
                return err_resp(&CgrmError::new(
                    "ERR_SYNTAX",
                    format!("DSL syntax error: {e}"),
                    Some("Use infix math/bitwise syntax (**, *, /, +, -, &, ^, |, ~, rotr32, add_mod32, sqrt, sin, cos, exp, log) with ';' or newlines.".into()),
                ));
            }
        };
        // Code that works with bits surely means XOR.
        if src.contains('^') && !["&", "|", "~", "0x", "0X", "rotr32", "add_mod32", "bit_"].iter().any(|op| src.contains(op)) {
            self.with_notes(|notes| add_note(notes, XOR_NOTE.into()));
        }
        if let (Some(name), Some(last)) = (bind, stmts.last_mut()) {
            // The last value gets this name too.
            match last.target.clone() {
                None => last.target = Some(name.to_string()),
                Some(target) if target != name => stmts.push(DslStatement {
                    target: Some(name.to_string()),
                    expr: DslExpr::Ast(AstExpr::Var { name: target }),
                }),
                Some(_) => {}
            }
        }
        let mut last_val = EvalValue::Scalar(0.0, ZERO_DIMS);
        let mut last_is_bit = false;
        let mut last_op: Option<&str> = None;
        let mut bound_map = serde_json::Map::new();

        for iter_idx in 0..repeat {
            let mut loop_vars: HashMap<String, EvalValue> = HashMap::new();
            if repeat > 1 {
                loop_vars.insert("i".into(), EvalValue::Scalar(iter_idx as f64, ZERO_DIMS));
            }
            for stmt in &stmts {
                let val = match self.eval_dsl(&stmt.expr, false, trace_log.as_deref_mut(), Some(&loop_vars)) {
                    Ok(v) => v,
                    Err(e) => return err_resp(&e),
                };
                last_is_bit = is_bitwise_dsl(&stmt.expr);
                last_op = dsl_op(&stmt.expr);
                if let Some(target) = &stmt.target {
                    let results = if let EvalValue::Record(r) = &val { r.fields.len() } else { 1 };
                    if let Err(e) = self.spend_steps(results * self.names_in_memory()) {
                        return err_resp(&e);
                    }
                    match &val {
                        EvalValue::List(list) => {
                            if let Err(e) = check_stored(self.model.bind_list(target, list.clone())) {
                                return err_resp(&e);
                            }
                            let mut entry = json!({ "n": list.items.len() });
                            if let Some(unit) = unit_label(last_op, list.dims) {
                                entry["unit"] = json!(unit);
                            }
                            bound_map.insert(target.clone(), entry);
                        }
                        EvalValue::Record(record) => {
                            let parts = match check_stored(self.model.bind_record(target, record)) {
                                Ok(res) => res["parts"].as_array().cloned().unwrap_or_default(),
                                Err(e) => return err_resp(&e),
                            };
                            let names: Vec<String> =
                                parts.iter().map(|p| p.as_str().unwrap_or_default().to_string()).collect();
                            match self.fields_json(record, &names) {
                                Ok(fields) => bound_map.extend(fields),
                                Err(e) => return err_resp(&e),
                            }
                        }
                        EvalValue::Dual(d, dims) => {
                            // Only the last pass of a loop is reported, so only that one needs the full err.
                            let sigmas = self.merged_sigmas();
                            let mut err = d.first_order(&sigmas);
                            if iter_idx + 1 == repeat {
                                let mut entry = match self.quantity_json(d, &sigmas) {
                                    Ok(entry) => entry,
                                    Err(e) => return err_resp(&e),
                                };
                                err = entry["err_rss"].as_f64().unwrap_or(err);
                                if let Some(unit) = unit_label(last_op, *dims) {
                                    entry["unit"] = json!(unit);
                                }
                                bound_map.insert(target.clone(), entry);
                            }
                            if let Err(e) = check_stored(self.model.bind_scalar(target, d.clone(), Some(err), *dims)) {
                                return err_resp(&e);
                            }
                        }
                        EvalValue::Scalar(x, dims) => {
                            if let Err(e) = check_stored(self.model.bind_scalar(target, DualNumber::constant(*x), None, *dims)) {
                                return err_resp(&e);
                            }
                            if last_is_bit {
                                bound_map.insert(target.clone(), json!(format!("0x{:08x}", (*x as u64 & 0xFFFF_FFFF) as u32)));
                            } else if let Some(unit) = unit_label(last_op, *dims) {
                                bound_map.insert(target.clone(), json!({"value": x, "unit": unit}));
                            } else {
                                bound_map.insert(target.clone(), json!(x));
                            }
                        }
                        _ => {
                            return err_resp(&CgrmError::new(
                                "ERR_DOMAIN",
                                format!("Cannot bind non-scalar result to '{target}' in DSL."),
                                None,
                            ));
                        }
                    }
                }
                last_val = val;
            }
        }
        let dt_ms = round4(t0.elapsed().as_secs_f64() * 1000.0);
        let last_is_bound = stmts.last().is_some_and(|s| s.target.is_some());
        let mut out = match last_val {
            // The fields are in bound_vars, under the names that later expressions use.
            EvalValue::Record(record) if last_is_bound => json!({ "ok": true, "kind": record.kind, "latency_ms": dt_ms }),
            EvalValue::Record(record) => {
                let mut obj = match self.record_json(&record) {
                    Ok(obj) => obj,
                    Err(e) => return err_resp(&e),
                };
                obj["latency_ms"] = json!(dt_ms);
                obj
            }
            EvalValue::List(list) => {
                let mut obj = if last_is_bound {
                    let values = list.values();
                    let (low, high) = (crate::stats::smallest(&values), crate::stats::largest(&values));
                    json!({ "ok": true, "kind": "list", "n": values.len(), "min": low, "max": high })
                } else {
                    match self.list_json(&list, last_op) {
                        Ok(obj) => obj,
                        Err(e) => return err_resp(&e),
                    }
                };
                if let Some(unit) = unit_label(last_op, list.dims) {
                    obj["unit"] = json!(unit);
                }
                obj["latency_ms"] = json!(dt_ms);
                obj
            }
            EvalValue::Dual(d, dims) => {
                let mut prop = match self.uncertainty(&d, &self.merged_sigmas(), None) {
                    Ok(found) => d.to_json(&found),
                    Err(e) => return err_resp(&e),
                };
                prop["ok"] = json!(true);
                prop["kind"] = json!("dual");
                if let Some(unit) = unit_label(last_op, dims) {
                    prop["unit"] = json!(unit);
                }
                prop["latency_ms"] = json!(dt_ms);
                prop
            }
            EvalValue::Bool(b) => json!({ "ok": true, "kind": "bool", "value": b, "latency_ms": dt_ms }),
            EvalValue::Scalar(x, dims) => {
                let mut obj = json!({ "ok": true, "kind": "scalar", "value": x, "latency_ms": dt_ms });
                if let Some(unit) = unit_label(last_op, dims) {
                    obj["unit"] = json!(unit);
                }
                if last_is_bit {
                    obj["hex"] = json!(format!("0x{:08x}", (x as u64 & 0xFFFF_FFFF) as u32));
                }
                obj
            }
            _ => return err_resp(&CgrmError::new("ERR_DOMAIN", "Unexpected DSL result type.", None)),
        };
        if repeat > 1 {
            out["iterations"] = json!(repeat);
        }
        if !bound_map.is_empty() {
            out["bound_vars"] = Value::Object(bound_map);
        }
        if let Some(t) = trace_log {
            out["trace"] = Value::Array(t.clone());
        }
        out
    }

    fn eval_dsl(
        &self,
        node: &DslExpr,
        prefer_vector: bool,
        mut trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let value = match node {
            DslExpr::Ast(a) => self.eval_node(a, prefer_vector, trace_log, local_vars),
            DslExpr::MolarMass { formula } => {
                let mass_si = compute_molar_mass_kg_per_mol(formula)
                    .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))?;
                if let Some(note) = molar_mass_note(formula) {
                    self.with_notes(|notes| add_note(notes, note));
                }
                Ok(EvalValue::Scalar(mass_si, [0, 1, 0, 0, 0, -1, 0]))
            }
            DslExpr::Solve { expr, var, x0 } => self.eval_solve(expr, var, x0, local_vars),
            DslExpr::Integrate { expr, var, a, b } => self.eval_integrate(expr, var, a, b, local_vars),
            DslExpr::List(items) => self.eval_list(items, trace_log, local_vars),
            DslExpr::DataCall { name, args } => self.eval_data_call(name, args, trace_log, local_vars),
            DslExpr::FitCurve { y, model, start } => self.eval_fit_curve(y, model, start, local_vars),
            DslExpr::Law { name, args } => self.eval_law(name, args, trace_log, local_vars),
            DslExpr::IndexedVar { base, index } => {
                let iv = self.eval_dsl(index, false, None, local_vars)?;
                let EvalValue::Scalar(idx_f, idx_dims) = iv else {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Index for '{base}[...]' must be an integer."), None));
                };
                if idx_dims != ZERO_DIMS || !idx_f.is_finite() || idx_f.trunc() != idx_f || idx_f < 0.0 {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Index for '{base}[...]' must be a dimensionless >= 0 integer."), None));
                }
                if let Some(key) = self.model.resolve_list_key(base) {
                    let list = &self.model.list_store[&key].1;
                    let (at, n) = (idx_f as usize, list.items.len());
                    let point = list.items.get(at).ok_or_else(|| {
                        let message = format!("'{base}' has {n} values, numbered from 0; got index {at}.");
                        CgrmError::new("ERR_DOMAIN", message, None)
                    })?;
                    let point = from_dual(point.clone(), list.dims);
                    self.spend_steps(size(&point))?;
                    return Ok(point);
                }
                let target = format!("{base}{}", idx_f as usize);
                self.lookup_var(&target, prefer_vector, None)
            }
            DslExpr::Un { op, a } => {
                let child_pref = prefer_vector && matches!(op.as_str(), "neg" | "inv" | "rev");
                let av = self.eval_dsl(a, child_pref, trace_log.as_deref_mut(), local_vars)?;
                self.apply_unary(op, av, trace_log)
            }
            DslExpr::Bin { op, a, b } => {
                if matches!(op.as_str(), "dot" | "wedge" | "geo") {
                    let av = self.eval_dsl(a, true, trace_log.as_deref_mut(), local_vars)?;
                    let bv = self.eval_dsl(b, true, trace_log.as_deref_mut(), local_vars)?;
                    return self.apply_binary(op, av, bv, trace_log);
                }
                let av = self.eval_dsl(a, false, trace_log.as_deref_mut(), local_vars)?;
                let bv = self.eval_dsl(b, false, trace_log.as_deref_mut(), local_vars)?;
                self.apply_binary(op, av, bv, trace_log)
            }
        }?;
        self.spend_steps(size(&value))?;
        Ok(value)
    }

    // --- Lists of data ---

    fn eval_list(
        &self,
        items: &[DslExpr],
        mut trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let mut list = DataList { items: Vec::with_capacity(items.len()), dims: ZERO_DIMS };
        for (i, item) in items.iter().enumerate() {
            let val = self.eval_dsl(item, false, trace_log.as_deref_mut(), local_vars)?;
            let (point, dims) = number(&val, &format!("Value {i} of the list"))?;
            if i > 0 && dims != list.dims {
                let (first, other) = (format_dims(list.dims), format_dims(dims));
                return Err(CgrmError::new(
                    "ERR_DIMENSION_MISMATCH",
                    format!("The values of a list must have the same unit: value 0 is [{first}] and value {i} is [{other}]."),
                    None,
                ));
            }
            list.dims = dims;
            list.items.push(point);
        }
        Ok(EvalValue::List(list))
    }

    /// Apply an operator value by value. A single number goes with every value of a list.
    fn listwise(
        &self,
        op: &str,
        operands: &[&EvalValue],
        apply: impl Fn(&[EvalValue]) -> Result<EvalValue, CgrmError>,
    ) -> Result<EvalValue, CgrmError> {
        let lengths: Vec<usize> = operands
            .iter()
            .filter_map(|v| if let EvalValue::List(x) = v { Some(x.items.len()) } else { None })
            .collect();
        let n = lengths[0];
        if let Some(other) = lengths.iter().find(|m| **m != n) {
            let message = format!("Operator '{op}' needs lists of the same length, got {n} and {other}.");
            return Err(CgrmError::new("ERR_DOMAIN", message, None));
        }
        let mut list = DataList { items: Vec::with_capacity(n), dims: ZERO_DIMS };
        for i in 0..n {
            let args: Vec<EvalValue> = operands
                .iter()
                .map(|v| match v {
                    EvalValue::List(x) => EvalValue::Dual(x.items[i].clone(), x.dims),
                    single => (*single).clone(),
                })
                .collect();
            let val = apply(&args).map_err(|mut e| {
                if e.code == "ERR_DOMAIN" {
                    e.message.push_str(&format!(" (value {i} of the list)"));
                }
                e
            })?;
            let (point, dims) = number(&val, &format!("Operator '{op}'"))?;
            if i > 0 && dims != list.dims {
                let message = format!("Operator '{op}' gives values with different units, so they cannot form a list.");
                return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", message, None));
            }
            list.dims = dims;
            list.items.push(point);
        }
        Ok(EvalValue::List(list))
    }

    fn eval_data_call(
        &self,
        name: &str,
        args: &[DslExpr],
        mut trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.eval_dsl(arg, false, trace_log.as_deref_mut(), local_vars)?);
        }
        let EvalValue::List(first) = &values[0] else {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("{name}() needs a list of data."),
                Some(
                    "Declare it with assert and \"o\": [1.2, 1.4, 1.3], or write [1.2, 1.4, 1.3] in the code.".into(),
                ),
            ));
        };
        if values.len() == 1 {
            let (val, dims) = self.with_notes(|notes| data::summarize(name, first, notes))?;
            return Ok(from_dual(val, dims));
        }
        self.spend_steps(self.names_in_memory())?;
        let sigmas = self.merged_sigmas();
        if matches!(name, "fit_line" | "fit_poly") {
            let EvalValue::List(y) = &values[1] else {
                return Err(CgrmError::new("ERR_DOMAIN", format!("{name}() needs two lists: x and y."), None));
            };
            let mut degree = 1.0;
            if name == "fit_poly" {
                let (power, dims) = number(&values[2], "The degree")?;
                degree = power.val;
                if dims != ZERO_DIMS || degree.fract() != 0.0 || !(1.0..=5.0).contains(&degree) {
                    return Err(CgrmError::new("ERR_DOMAIN", "fit_poly() needs a degree from 1 to 5.", None));
                }
            }
            let allow = |work: usize| self.has_steps_for(work);
            let fit = self.with_notes(|notes| data::fit_polynomial(name, first, y, degree as usize, &sigmas, &allow, notes));
            return fit.map(EvalValue::Record);
        }
        let mut tested = Vec::with_capacity(values.len());
        for value in values {
            tested.push(match value {
                EvalValue::List(list) => TestArg::List(list),
                other => {
                    let (val, dims) = number(&other, &format!("An argument of {name}()"))?;
                    TestArg::Number(val, dims)
                }
            });
        }
        self.with_notes(|notes| data::hypothesis_test(name, &tested, &sigmas, notes)).map(EvalValue::Record)
    }

    fn eval_fit_curve(
        &self,
        y: &DslExpr,
        model: &DslExpr,
        start: &[(String, DslExpr)],
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let EvalValue::List(y) = self.eval_dsl(y, false, None, local_vars)? else {
            return Err(CgrmError::new("ERR_DOMAIN", "fit_curve() needs the list of y data first.", None));
        };
        let mut first = Vec::with_capacity(start.len());
        for (name, expr) in start {
            let val = self.eval_dsl(expr, false, None, local_vars)?;
            let (val, dims) = number(&val, &format!("The starting value of '{name}'"))?;
            first.push((name.clone(), val.val, dims));
        }
        let mut vars = local_vars.cloned().unwrap_or_default();
        let evaluate = |params: Vec<DualNumber>| {
            for ((name, _, dims), p) in first.iter().zip(params) {
                vars.insert(name.clone(), EvalValue::Dual(p, *dims));
            }
            match self.eval_dsl(model, false, None, Some(&vars))? {
                EvalValue::List(list) => Ok(list),
                other => {
                    let (val, dims) = number(&other, "The model of fit_curve()")?;
                    Ok(DataList { items: vec![val], dims })
                }
            }
        };
        // The model may add its own notes, so the fit must not hold the lock while it runs.
        let mut notes = Notes::new();
        self.spend_steps(self.names_in_memory())?;
        let allow = |work: usize| self.has_steps_for(work);
        let record = data::fit_curve(&y, evaluate, &first, &self.merged_sigmas(), &allow, &mut notes)?;
        self.with_notes(|all| notes.into_iter().for_each(|note| add_note(all, note)));
        Ok(EvalValue::Record(record))
    }

    // --- Known laws ---

    /// The fit that a name belongs to: `f` and `f_slope` are both of `f`.
    fn fit_named(&self, name: &str) -> Option<String> {
        let fit = name.strip_suffix("_slope").unwrap_or(name);
        let parts = self.model.record_store.get(fit)?;
        parts.contains(&format!("{fit}_slope")).then(|| fit.to_string())
    }

    /// A law of the library, solved for what was asked and evaluated as any other formula.
    fn eval_law(
        &self,
        name: &str,
        args: &[(Option<String>, DslExpr)],
        mut trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let call = laws::read(name, args, |name| self.fit_named(name))?;
        let law = call.law;
        let defined = |expr: &DslExpr| self.eval_dsl(expr, false, None, local_vars).is_ok();
        let mut given: HashMap<String, EvalValue> = HashMap::new();
        let (wanted, text, line) = match &call.fit {
            None => {
                let wanted = call.wanted_symbol(defined)?;
                (wanted, &law.solve[wanted], None)
            }
            Some(fit) => {
                let (slope, line, turned) = self.law_line(law, fit, trace_log.as_deref_mut(), local_vars)?;
                let wanted = call.slope_gives(line)?;
                given.insert("slope".into(), slope);
                (wanted, &line.slope[wanted], Some((line, turned)))
            }
        };
        call.check_values(wanted, text, defined)?;
        for sym in &law.symbols {
            if let Some(expr) = call.values.get(sym.s.as_str()).filter(|_| sym.s != wanted) {
                let value = self.eval_dsl(expr, false, trace_log.as_deref_mut(), local_vars)?;
                given.insert(sym.s.clone(), law_value(law, sym, value)?);
            } else if let Some(constant) = &sym.default {
                given.insert(sym.s.clone(), self.lookup_var(constant, false, None)?);
            }
        }
        for (name, (number, unit)) in &law.constants {
            let spec = law_unit(unit)?;
            given.insert(name.clone(), EvalValue::Scalar(number * spec.scale, spec.dims));
        }
        let result = self.eval_dsl(&laws::formula(text)?, false, trace_log, Some(&given))?;
        self.with_notes(|notes| add_note(notes, call.note(wanted, text, line)));
        Ok(result)
    }

    /// The slope of a fit, the line of the law that it belongs to, and whether its axes are swapped.
    fn law_line(
        &self,
        law: &'static Law,
        fit: &Fitted,
        trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<(EvalValue, &'static Line, bool), CgrmError> {
        let (slope, y_dims) = match fit {
            Fitted::Named(name) => {
                let intercept = self.lookup_var(&format!("{name}_intercept"), false, None)?;
                let (_, y_dims) = number(&intercept, "The intercept")?;
                (self.lookup_var(&format!("{name}_slope"), false, None)?, Some(y_dims))
            }
            Fitted::Slope(expr) => (self.eval_dsl(expr, false, trace_log, local_vars)?, None),
        };
        if matches!(slope, EvalValue::Record(_)) {
            let message = format!("law({}) has a fit without a name.", law.name);
            return Err(CgrmError::new("ERR_DOMAIN", message, Some(laws::NAME_FIT.into())));
        }
        let (_, slope_dims) = number(&slope, &format!("The slope in law({})", law.name))?;
        if law.lines.is_empty() {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("The library has no straight line for {}.", law.name),
                Some(format!("Give it values: {}", law.describe(true))),
            ));
        }
        let mut ones: HashMap<String, EvalValue> = HashMap::new();
        for sym in &law.symbols {
            let dims = if sym.unit == "any" { ZERO_DIMS } else { law_unit(&sym.unit)?.dims };
            ones.insert(sym.s.clone(), EvalValue::Scalar(1.0, dims));
        }
        let dims_of = |text: &str| {
            let value = self.eval_dsl(&laws::formula(text)?, false, None, Some(&ones))?;
            number(&value, "A line of a law").map(|(_, dims)| dims)
        };
        let mut found = Vec::new();
        for line in &law.lines {
            let (y, x) = (dims_of(&line.y)?, dims_of(&line.x)?);
            for (turned, up, across) in [(false, y, x), (true, x, y)] {
                if dims_sub(up, across).is_ok_and(|dims| dims == slope_dims) && y_dims.is_none_or(|dims| dims == up) {
                    found.push((line, turned));
                }
            }
        }
        let [(line, turned)] = found[..] else {
            if found.len() > 1 {
                return Err(CgrmError::new(
                    "ERR_DOMAIN",
                    format!("The slope fits several lines of {}.", law.name),
                    Some(format!("Name the fit: f = {}.", law.lines_text())),
                ));
            }
            let axes = match y_dims.map(|y| (y, dims_sub(y, slope_dims))) {
                Some((y, Ok(x))) => format!(" This one has [{}] against [{}].", format_dims(y), format_dims(x)),
                _ => String::new(),
            };
            let unit = format_dims(slope_dims);
            return Err(CgrmError::new(
                "ERR_DIMENSION_MISMATCH",
                format!("That is not a straight line of {}: its slope is in [{unit}].{axes}", law.name),
                Some(format!("Fit f = {}, with the lists in their units.", law.lines_text())),
            ));
        };
        let slope = if turned {
            self.apply_binary("div", EvalValue::Scalar(1.0, ZERO_DIMS), slope, None)?
        } else {
            slope
        };
        Ok((slope, line, turned))
    }

    /// Newton-Raphson root. Converges on the step relative to x, so equations in tiny units work.
    ///
    /// The root carries the uncertainty of the variables in the equation: dx/dp = -(df/dp) / (df/dx).
    fn eval_solve(
        &self,
        expr: &DslExpr,
        var: &str,
        x0_expr: &DslExpr,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let mut x = match self.eval_dsl(x0_expr, false, None, local_vars)? {
            EvalValue::Scalar(v, d) if d == ZERO_DIMS => v,
            EvalValue::Dual(dn, d) if d == ZERO_DIMS => dn.val,
            _ => return Err(CgrmError::new("ERR_DOMAIN", "solve() initial guess x0 must be a dimensionless scalar.", None)),
        };
        let solve_key = format!("__solve_{var}");

        let residual = |at: f64| -> Result<DualNumber, CgrmError> {
            let mut vars = local_vars.cloned().unwrap_or_default();
            vars.insert(var.to_string(), EvalValue::Dual(DualNumber::variable(&solve_key, at), ZERO_DIMS));
            let out = self.eval_dsl(expr, false, None, Some(&vars))?;
            lift_dual(&out)
                .map(|(f, _)| f)
                .ok_or_else(|| CgrmError::new("ERR_DOMAIN", "solve() expression must evaluate to a scalar.", None))
        };
        let attempt = |at: f64| self.draft(|| residual(at));
        let root = |at: f64| -> Result<EvalValue, CgrmError> {
            DualNumber::root(&solve_key, at, &residual(at)?)
                .map(|found| from_dual(found, ZERO_DIMS))
                .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
        };

        let (mut best_x, mut best_f) = (x, f64::INFINITY);
        for _ in 0..SOLVE_MAX_ITERATIONS {
            let f = attempt(x)?;
            if f.val == 0.0 {
                return root(x);
            }
            let dfx = f.partials.get(&solve_key).copied().unwrap_or(0.0);
            if dfx == 0.0 || !dfx.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", format!("solve() zero or non-finite derivative at {var}={x}."), None));
            }
            let step = f.val / dfx;
            let x_next = x - step;
            if !x_next.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", "solve() diverged to a non-finite value.", None));
            }
            // Rounding noise can stop the residual from shrinking before the step is tiny (double roots).
            if f.val.abs() >= best_f && step.abs() <= SOLVE_STALL_TOL * x.abs() {
                return root(best_x);
            }
            if f.val.abs() < best_f {
                best_x = x;
                best_f = f.val.abs();
            }
            x = x_next;
            if step.abs() <= SOLVE_REL_TOL * x.abs() {
                return root(x);
            }
        }
        Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("solve() did not converge within {SOLVE_MAX_ITERATIONS} Newton-Raphson iterations (last {var}={x})."),
            None,
        ))
    }

    /// Adaptive 16-point Gauss-Legendre quadrature that keeps the unit and uncertainty of the integrand.
    ///
    /// Each panel is compared with its two halves and split until both agree. A divergent integral never
    /// agrees and returns ERR_DOMAIN. A feature much narrower than (b - a) / 256 can still go unseen.
    fn eval_integrate(
        &self,
        expr: &DslExpr,
        var: &str,
        a_expr: &DslExpr,
        b_expr: &DslExpr,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let bound = |e: &DslExpr| -> Result<DualNumber, CgrmError> {
            match lift_dual(&self.eval_dsl(e, false, None, local_vars)?) {
                Some((d, dims)) if dims == ZERO_DIMS => Ok(d),
                _ => Err(CgrmError::new(
                    "ERR_DOMAIN",
                    "integrate() bounds a and b must be dimensionless scalars.",
                    None,
                )),
            }
        };
        let lower = bound(a_expr)?;
        let upper = bound(b_expr)?;

        let vars = RefCell::new(local_vars.cloned().unwrap_or_default());
        let dims = Cell::new(ZERO_DIMS);
        let curved = Cell::new(lower.uncertain() || upper.uncertain());
        let integrand = |at: DualNumber| -> Result<DualNumber, CgrmError> {
            vars.borrow_mut().insert(var.to_string(), from_dual(at, ZERO_DIMS));
            let (y, y_dims) = lift_dual(&self.eval_dsl(expr, false, None, Some(&vars.borrow()))?)
                .ok_or_else(|| CgrmError::new("ERR_DOMAIN", "integrate() integrand must evaluate to a scalar.", None))?;
            dims.set(y_dims);
            curved.set(curved.get() || y.curve.is_some());
            Ok(y)
        };

        // Integral and integral of the magnitude, for the value (key "") and for each partial derivative.
        type PanelSums = BTreeMap<String, (f64, f64)>;
        let panel = |lo: f64, hi: f64| -> Result<PanelSums, CgrmError> {
            let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            let mut acc = PanelSums::new();
            for (xi, wi) in GAUSS_LEGENDRE_16 {
                let y = self.draft(|| integrand(DualNumber::constant(mid + half * xi)))?;
                let value = std::iter::once((String::new(), y.val));
                for (key, g) in value.chain(y.partials) {
                    let sums = acc.entry(key).or_insert((0.0, 0.0));
                    sums.0 += wi * g;
                    sums.1 += wi * g.abs();
                }
            }
            for sums in acc.values_mut() {
                *sums = (half * sums.0, half.abs() * sums.1);
            }
            Ok(acc)
        };
        let not_converged = || {
            CgrmError::new(
                "ERR_DOMAIN",
                format!("integrate() did not converge on [{}, {}]; the integral may diverge.", lower.val, upper.val),
                Some("Check for a singularity inside the interval, or split the integral around it.".into()),
            )
        };
        let get = |sums: &PanelSums, key: &str| sums.get(key).copied().unwrap_or((0.0, 0.0));

        // Integral, integral of the magnitude and estimated error per key, and the panels used.
        type Refined = (BTreeMap<String, (f64, f64, f64)>, Vec<(f64, f64)>);
        let refine = |edges: &[f64]| -> Result<Refined, CgrmError> {
            let mut pending: Vec<(f64, f64, PanelSums)> = Vec::new();
            let mut scale: BTreeMap<String, f64> = BTreeMap::new();
            for pair in edges.windows(2) {
                let whole = panel(pair[0], pair[1])?;
                for (key, sums) in &whole {
                    *scale.entry(key.clone()).or_insert(0.0) += sums.1;
                }
                pending.push((pair[0], pair[1], whole));
            }
            pending.reverse();

            let mut done: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new();
            let mut accepted = Vec::new();
            let mut splits = 0usize;
            while let Some((lo, hi, whole)) = pending.pop() {
                let mid = 0.5 * (lo + hi);
                if lo != hi && (mid == lo || mid == hi) {
                    return Err(not_converged());
                }
                let (left, right) = (panel(lo, mid)?, panel(mid, hi)?);
                let keys: BTreeSet<String> = whole.keys().chain(left.keys()).chain(right.keys()).cloned().collect();
                let halves: Vec<(String, f64, f64, f64)> = keys
                    .into_iter()
                    .map(|key| {
                        let (l, r) = (get(&left, &key), get(&right, &key));
                        let total = l.0 + r.0;
                        let gap = (get(&whole, &key).0 - total).abs();
                        (key, total, l.1 + r.1, gap)
                    })
                    .collect();
                let agrees = halves
                    .iter()
                    .all(|(key, _, _, gap)| *gap <= INTEGRATE_PANEL_TOL * scale.get(key).copied().unwrap_or(0.0));
                if agrees {
                    for (key, total, size, gap) in halves {
                        let acc = done.entry(key).or_insert((0.0, 0.0, 0.0));
                        acc.0 += total;
                        acc.1 += size;
                        acc.2 += gap;
                    }
                    accepted.push((lo, hi));
                    continue;
                }
                splits += 1;
                if splits > INTEGRATE_MAX_SPLITS {
                    return Err(not_converged());
                }
                for (key, _, size, _) in halves {
                    let old = get(&whole, &key).1;
                    *scale.entry(key).or_insert(0.0) += size - old;
                }
                pending.push((mid, hi, right));
                pending.push((lo, mid, left));
            }
            if done.values().any(|(_, size, err)| *err > INTEGRATE_TOTAL_TOL * size) {
                return Err(not_converged());
            }
            Ok((done, accepted))
        };

        let width = upper.val - lower.val;
        let mut edges: Vec<f64> =
            (0..INTEGRATE_PANELS).map(|p| lower.val + p as f64 * (width / INTEGRATE_PANELS as f64)).collect();
        edges.push(upper.val);
        let (mut done, mut accepted) = refine(&edges)?;
        let size_of = |done: &BTreeMap<String, (f64, f64, f64)>| done.get("").map_or(0.0, |sums| sums.1);
        // The ends of an interval may be singular.
        let limit = RefCell::new(None);
        let draft_value = |at: f64| match self.draft(|| integrand(DualNumber::constant(at))) {
            Ok(y) => y.val,
            Err(e) => {
                if e.code == "ERR_LIMIT" {
                    limit.replace(Some(e));
                }
                f64::NAN
            }
        };
        let unseen = unseen_points(&draft_value, lower.val, upper.val, &accepted, size_of(&done));
        if let Some(e) = limit.take() {
            return Err(e);
        }
        if let Some(first) = unseen.first() {
            edges.extend(&unseen);
            edges.sort_by(f64::total_cmp);
            edges.dedup();
            if width < 0.0 {
                edges.reverse();
            }
            match refine(&edges) {
                Ok(better) => (done, accepted) = better,
                Err(e) if e.code == "ERR_LIMIT" => return Err(e),
                Err(_) => {
                    let note = format!(
                        "WARNING: the integrand changes sharply near {var} = {}, and the integral may leave that part out; \
                         split it there",
                        short(*first)
                    );
                    self.with_notes(|notes| add_note(notes, note));
                }
            }
        }
        if size_of(&done) == 0.0 && width != 0.0 {
            self.with_notes(|notes| add_note(notes, ZERO_INTEGRAND_NOTE.into()));
        }

        let noise = 4e-16 * done.get("").map_or(0.0, |(_, size, _)| *size);
        let mut partials: BTreeMap<String, f64> = done.into_iter().map(|(key, acc)| (key, acc.0)).collect();
        let value = partials.remove("").unwrap_or(0.0);
        for (edge, sign) in [(&upper, 1.0), (&lower, -1.0)] {
            if !edge.partials.is_empty() {
                let y = sign * integrand(DualNumber::constant(edge.val))?.val;
                for (key, g) in &edge.partials {
                    *partials.entry(key.clone()).or_insert(0.0) += y * g;
                }
            }
        }
        partials.retain(|_, g| *g != 0.0);
        if !value.is_finite() || partials.values().any(|g| !g.is_finite()) {
            return Err(CgrmError::new("ERR_DOMAIN", "integrate() produced a non-finite result.", None));
        }
        let mut result = DualNumber { val: value, partials, curve: None, noise };
        if curved.get() {
            result.curve = if self.drafts.load(Relaxed) > 0 {
                Some(Curve::draft())
            } else {
                integral_curve(&integrand, &lower, &upper, &accepted)?
            };
        }
        Ok(from_dual(result, dims.get()))
    }

    /// Evaluate something that only the search for a result needs.
    fn draft<T>(&self, action: impl FnOnce() -> T) -> T {
        self.drafts.fetch_add(1, Relaxed);
        let out = action();
        self.drafts.fetch_sub(1, Relaxed);
        out
    }

    fn lookup_var(
        &self,
        name: &str,
        prefer_vector: bool,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        if !prefer_vector {
            if let Some(lv) = local_vars.and_then(|m| m.get(name)) {
                return Ok(lv.clone());
            }
        }
        if prefer_vector {
            if let Some(sl) = self.model.vec_slice(name) {
                return Ok(EvalValue::Vector(sl.to_vec()));
            }
            if self.model.resolve_list_key(name).is_some() {
                return Err(CgrmError::new(
                    "ERR_DOMAIN",
                    format!("'{name}' is a list of data, not a concept."),
                    Some("For lists write sum(x*y).".into()),
                ));
            }
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("Variable '{name}' is a scalar, not a Clifford vector in vault."),
                Some("Use an entity present in vault for dot/wedge/geo.".into()),
            ));
        }
        if let Some(key) = self.model.resolve_scalar_key(name) {
            let val = self.model.scalar_store[&key].1;
            let dims = self.model.scalar_dims_store.get(&key).copied().unwrap_or(ZERO_DIMS);
            if let Some(bound) = self.model.scalar_bound_store.get(&key) {
                return Ok(EvalValue::Dual(bound.clone(), dims));
            }
            if self.model.scalar_err_store.contains_key(&key) {
                return Ok(EvalValue::Dual(DualNumber::variable(&key, val), dims));
            }
            return Ok(EvalValue::Scalar(val, dims));
        }
        if let Some(key) = self.model.resolve_list_key(name) {
            return Ok(EvalValue::List(self.model.list_store[&key].1.clone()));
        }
        if let Some(parts) = self.model.record_store.get(name) {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("'{name}' has several results."),
                Some(format!("Use one of: {}.", parts.join(", "))),
            ));
        }
        if let Some(c) = lookup_codata(name) {
            if c.err > 0.0 {
                return Ok(EvalValue::Dual(DualNumber::variable(name, c.value), c.dims));
            }
            return Ok(EvalValue::Scalar(c.value, c.dims));
        }
        // A number declared as 'M' must not silently turn into the concept vector 'm'.
        let low = name.to_lowercase();
        let case_clash = self.model.scalar_store.keys().any(|k| k.to_lowercase() == low);
        if !case_clash {
            if let Some(sl) = self.model.vec_slice(name) {
                return Ok(EvalValue::Vector(sl.to_vec()));
            }
        }
        Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("Variable '{name}' is not defined."),
            Some(undefined_variable_hint(name, self.model.scalar_store.keys(), std::iter::empty())),
        ))
    }

    fn eval_node(
        &self,
        node: &AstExpr,
        prefer_vector: bool,
        mut trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let value = match node {
            AstExpr::Num { v } => Ok(EvalValue::Scalar(*v, ZERO_DIMS)),
            AstExpr::Var { name } => self.lookup_var(name, prefer_vector, local_vars),
            AstExpr::Un { op, a } => {
                let child_pref = prefer_vector && matches!(op.as_str(), "neg" | "inv" | "rev");
                let av = self.eval_node(a, child_pref, trace_log.as_deref_mut(), local_vars)?;
                self.apply_unary(op, av, trace_log)
            }
            AstExpr::Bin { op, a, b } => {
                if matches!(op.as_str(), "dot" | "wedge" | "geo") {
                    let av = self.eval_node(a, true, trace_log.as_deref_mut(), local_vars)?;
                    let bv = self.eval_node(b, true, trace_log.as_deref_mut(), local_vars)?;
                    return self.apply_binary(op, av, bv, trace_log);
                }
                let (av, bv) = if matches!(op.as_str(), "add" | "sub") {
                    (
                        self.eval_node(a, prefer_vector, trace_log.as_deref_mut(), local_vars)?,
                        self.eval_node(b, prefer_vector, trace_log.as_deref_mut(), local_vars)?,
                    )
                } else if op == "mul" && prefer_vector {
                    let a_pref = matches!(a.as_ref(), AstExpr::Var { name } if self.model.vec_slice(name).is_some())
                        && !matches!(b.as_ref(), AstExpr::Var { .. });
                    let a_val = self.eval_node(a, a_pref, trace_log.as_deref_mut(), local_vars)?;
                    let b_val = self.eval_node(b, !matches!(a_val, EvalValue::Vector(_)), trace_log.as_deref_mut(), local_vars)?;
                    (a_val, b_val)
                } else {
                    (
                        self.eval_node(a, false, trace_log.as_deref_mut(), local_vars)?,
                        self.eval_node(b, false, trace_log.as_deref_mut(), local_vars)?,
                    )
                };
                self.apply_binary(op, av, bv, trace_log)
            }
        }?;
        self.spend_steps(size(&value))?;
        Ok(value)
    }

    fn apply_unary(&self, op: &str, a: EvalValue, trace_log: Option<&mut Vec<Value>>) -> Result<EvalValue, CgrmError> {
        reject_record(&[&a])?;
        if matches!(a, EvalValue::List(_)) && !LISTWISE_UNARY.contains(&op) && !DUAL_FUNCS.contains(&op) {
            let message = format!("Operator '{op}' works on one number, not on a list.");
            return Err(CgrmError::new("ERR_DOMAIN", message, None));
        }
        let path = match &a {
            EvalValue::List(_) => "dual_cl001",
            EvalValue::Dual(_, _) => "dual_cl001",
            EvalValue::Vector(_) | EvalValue::Multivector(_) => "clifford_cl128",
            _ if op == "bit_not" => "bitwise_u32",
            _ => "scalar_f64",
        };
        let res = match op {
            _ if matches!(a, EvalValue::List(_)) => {
                self.listwise(op, &[&a], |args| self.apply_unary(op, args[0].clone(), None))
            }
            "neg" => match a {
                EvalValue::Dual(d, da) => d.neg().map(|r| EvalValue::Dual(r, da)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None)),
                EvalValue::Scalar(x, da) => Ok(EvalValue::Scalar(-x, da)),
                EvalValue::Vector(v) => Ok(EvalValue::Vector(v.into_iter().map(|x| -x).collect())),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'neg' requires a scalar or vector.", None)),
            },
            "abs" => match a {
                EvalValue::Dual(d, da) => d.abs().map(|r| EvalValue::Dual(r, da)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None)),
                EvalValue::Scalar(x, da) => Ok(EvalValue::Scalar(x.abs(), da)),
                EvalValue::Vector(v) => Ok(EvalValue::Scalar(vec_norm(&v), ZERO_DIMS)),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'abs' requires a scalar or vector.", None)),
            },
            "not" => match a {
                EvalValue::Bool(b) => Ok(EvalValue::Bool(!b)),
                EvalValue::Dual(d, da) => {
                    if da != ZERO_DIMS {
                        return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", format!("Logical 'not' requires dimensionless operand, got [{}].", format_dims(da)), None));
                    }
                    Ok(EvalValue::Bool(d.val == 0.0))
                }
                EvalValue::Scalar(x, da) if x.is_finite() => {
                    if da != ZERO_DIMS {
                        return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", format!("Logical 'not' requires dimensionless operand, got [{}].", format_dims(da)), None));
                    }
                    Ok(EvalValue::Bool(x == 0.0))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'not' requires boolean or finite scalar.", None)),
            },
            "inv" => match a {
                EvalValue::Dual(d, da) => d.inv().map(|r| EvalValue::Dual(r, dims_neg(da))).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None)),
                EvalValue::Scalar(x, da) => {
                    if x == 0.0 {
                        return Err(CgrmError::new("ERR_DOMAIN", "Division by zero in 'inv(0)'.", Some("Operand must be non-zero.".into())));
                    }
                    if !(1.0 / x).is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", "Division overflowed float64.", None));
                    }
                    Ok(EvalValue::Scalar(1.0 / x, dims_neg(da)))
                }
                EvalValue::Vector(v) => {
                    let n2 = dot_slice(&v, &v);
                    if n2 == 0.0 || !n2.is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", "Zero-norm or non-finite vector cannot be inverted.", None));
                    }
                    Ok(EvalValue::Vector(v.into_iter().map(|x| x / n2).collect()))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'inv' requires a scalar or vector.", None)),
            },
            "rev" => match a {
                EvalValue::Multivector(mut mv) => {
                    mv.reversed = !mv.reversed;
                    Ok(EvalValue::Multivector(mv))
                }
                EvalValue::Scalar(_, _) | EvalValue::Dual(_, _) | EvalValue::Vector(_) => Ok(a),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'rev' requires scalar, vector, or multivector.", None)),
            },
            "bit_not" => Ok(EvalValue::Scalar((!to_u32(&a, op)?) as f64, ZERO_DIMS)),
            "sqrt" | "sin" | "cos" | "tan" | "exp" | "log" | "log10" => match a {
                EvalValue::Dual(d, da) => {
                    let out_d = if op == "sqrt" {
                        dims_sqrt(da).map_err(|m| CgrmError::new("ERR_DIMENSION_MISMATCH", m, None))?
                    } else {
                        if da != ZERO_DIMS {
                            return Err(CgrmError::new(
                                "ERR_DIMENSION_MISMATCH",
                                format!("Transcendental '{op}()' requires a dimensionless operand, got [{}].", format_dims(da)),
                                Some(DIMENSIONLESS_HINT.into()),
                            ));
                        }
                        ZERO_DIMS
                    };
                    let r = d.function(op).unwrap_or_else(|| Err(format!("Unknown function '{op}'.")));
                    r.map(|v| EvalValue::Dual(v, out_d)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
                }
                EvalValue::Scalar(x, da) => {
                    let out_d = if op == "sqrt" {
                        dims_sqrt(da).map_err(|m| CgrmError::new("ERR_DIMENSION_MISMATCH", m, None))?
                    } else {
                        if da != ZERO_DIMS {
                            return Err(CgrmError::new(
                                "ERR_DIMENSION_MISMATCH",
                                format!("Transcendental '{op}()' requires a dimensionless operand, got [{}].", format_dims(da)),
                                Some(DIMENSIONLESS_HINT.into()),
                            ));
                        }
                        ZERO_DIMS
                    };
                    let v = match op {
                        "sqrt" => {
                            if x < 0.0 { return Err(CgrmError::new("ERR_DOMAIN", "sqrt() requires a non-negative operand.", None)); }
                            x.sqrt()
                        }
                        "sin" => x.sin(),
                        "cos" => x.cos(),
                        "tan" => {
                            if x.cos().abs() < 1e-15 { return Err(CgrmError::new("ERR_DOMAIN", "tan() singularity near pi/2 + k*pi.", None)); }
                            x.tan()
                        }
                        "exp" => x.exp(),
                        "log10" => {
                            if x <= 0.0 { return Err(CgrmError::new("ERR_DOMAIN", "log10() requires a strictly positive operand.", None)); }
                            x.log10()
                        }
                        _ => {
                            if x <= 0.0 { return Err(CgrmError::new("ERR_DOMAIN", "log() requires a strictly positive operand.", None)); }
                            x.ln()
                        }
                    };
                    if !v.is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' overflowed float64."), None));
                    }
                    Ok(EvalValue::Scalar(v, out_d))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires a scalar operand."), None)),
            },
            _ if DUAL_FUNCS.contains(&op) => {
                let Some((d, da)) = lift_dual(&a) else {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires a scalar operand."), None));
                };
                if da != ZERO_DIMS {
                    return Err(CgrmError::new(
                        "ERR_DIMENSION_MISMATCH",
                        format!("Transcendental '{op}()' requires a dimensionless operand, got [{}].", format_dims(da)),
                        Some(DIMENSIONLESS_HINT.into()),
                    ));
                }
                let r = d
                    .function(op)
                    .unwrap_or_else(|| Err(format!("Unknown function '{op}'.")))
                    .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))?;
                Ok(match a {
                    EvalValue::Dual(..) => EvalValue::Dual(r, ZERO_DIMS),
                    _ => EvalValue::Scalar(r.val, ZERO_DIMS),
                })
            }
            _ => Err(CgrmError::new("ERR_INVALID_OP", format!("Unknown unary operator '{op}'."), None)),
        }?;
        if let Some(log) = trace_log {
            let step = log.len() + 1;
            log.push(json!({"step": step, "op": op, "path": path}));
        }
        Ok(res)
    }

    fn apply_binary(&self, op: &str, a: EvalValue, b: EvalValue, trace_log: Option<&mut Vec<Value>>) -> Result<EvalValue, CgrmError> {
        if matches!(op, "dot" | "wedge" | "geo") {
            let (EvalValue::Vector(va), EvalValue::Vector(vb)) = (a, b) else {
                return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires two Clifford vectors."), None));
            };
            if !va.iter().all(|x| x.is_finite()) || !vb.iter().all(|x| x.is_finite()) {
                return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' received a non-finite vector."), None));
            }
            let d = dot_slice(&va, &vb);
            if !d.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' overflowed float64."), None));
            }
            if op == "dot" {
                return Ok(EvalValue::Scalar(d, ZERO_DIMS));
            }
            let wn = wedge_norm(&va, &vb);
            if !wn.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' bivector norm overflowed."), None));
            }
            if op == "wedge" {
                return Ok(EvalValue::Scalar(wn, ZERO_DIMS));
            }
            return Ok(EvalValue::Multivector(Multivector {
                scalar: d,
                bivector_norm: 0.5 * wn,
                reversed: false,
            }));
        }

        if matches!(a, EvalValue::Multivector(_)) || matches!(b, EvalValue::Multivector(_)) {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("Operator '{op}' does not accept a 'geo' multivector operand."),
                Some("Only 'rev' can wrap a 'geo' multivector.".into()),
            ));
        }

        reject_record(&[&a, &b])?;
        let has_list = matches!(a, EvalValue::List(_)) || matches!(b, EvalValue::List(_));
        if has_list && !LISTWISE_BINARY.contains(&op) {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("Operator '{op}' works on single numbers, not on lists."),
                Some("min(x) and max(x) take one list; x[0] is the first value of x.".into()),
            ));
        }

        let mut path = "scalar_f64";
        let res = match op {
            _ if has_list => {
                path = "dual_cl001";
                self.listwise(op, &[&a, &b], |args| self.apply_binary(op, args[0].clone(), args[1].clone(), None))
            }
            "bit_xor" | "bit_and" | "bit_or" | "rotr32" | "add_mod32" => {
                path = "bitwise_u32";
                let ua = to_u32(&a, op)?;
                let ub = to_u32(&b, op)?;
                let out = match op {
                    "bit_xor" => ua ^ ub,
                    "bit_and" => ua & ub,
                    "bit_or" => ua | ub,
                    "rotr32" => ua.rotate_right(ub & 31),
                    _ => ua.wrapping_add(ub),
                };
                Ok(EvalValue::Scalar(out as f64, ZERO_DIMS))
            }
            "atan2" | "min" | "max" => {
                let (Some((da, dma)), Some((db, dmb))) = (lift_dual(&a), lift_dual(&b)) else {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Function '{op}' requires numbers."), None));
                };
                if dma != dmb {
                    return Err(CgrmError::new(
                        "ERR_DIMENSION_MISMATCH",
                        format!(
                            "Function '{op}' requires operands with the same unit, got [{}] and [{}].",
                            format_dims(dma),
                            format_dims(dmb)
                        ),
                        None,
                    ));
                }
                let r = if op == "atan2" { da.atan2(&db) } else { da.pick(&db, op) }
                    .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))?;
                let out_dims = if op == "atan2" { ZERO_DIMS } else { dma };
                if matches!(a, EvalValue::Dual(..)) || matches!(b, EvalValue::Dual(..)) {
                    path = "dual_cl001";
                    Ok(EvalValue::Dual(r, out_dims))
                } else {
                    Ok(EvalValue::Scalar(r.val, out_dims))
                }
            }
            "add" | "sub" => {
                if matches!(a, EvalValue::Dual(_, _)) || matches!(b, EvalValue::Dual(_, _)) {
                    path = "dual_cl001";
                    let (Some((da, dma)), Some((db, dmb))) = (lift_dual(&a), lift_dual(&b)) else {
                        return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires matching scalar or vector operands."), None));
                    };
                    if dma != dmb {
                        return Err(CgrmError::new(
                            "ERR_DIMENSION_MISMATCH",
                            format!("Cannot {op} incompatible SI dimensions [{}] and [{}].", format_dims(dma), format_dims(dmb)),
                            Some(same_dimensions_hint((da.val, dma), (db.val, dmb)).into()),
                        ));
                    }
                    let r = if op == "sub" { da.sub(&db) } else { da.add(&db) };
                    r.map(|v| EvalValue::Dual(v, dma)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
                } else {
                    match (a, b) {
                        (EvalValue::Scalar(x, dma), EvalValue::Scalar(y, dmb)) => {
                            if dma != dmb {
                                return Err(CgrmError::new(
                                    "ERR_DIMENSION_MISMATCH",
                                    format!("Cannot {op} incompatible SI dimensions [{}] and [{}].", format_dims(dma), format_dims(dmb)),
                                    Some(same_dimensions_hint((x, dma), (y, dmb)).into()),
                                ));
                            }
                            let res = if op == "sub" { x - y } else { x + y };
                            if !res.is_finite() {
                                return Err(CgrmError::new("ERR_DOMAIN", "Float64 addition/subtraction overflowed.", None));
                            }
                            Ok(EvalValue::Scalar(res, dma))
                        }
                        (EvalValue::Vector(va), EvalValue::Vector(vb)) => {
                            path = "clifford_cl128";
                            let out: Vec<f64> = if op == "add" {
                                va.iter().zip(&vb).map(|(x, y)| x + y).collect()
                            } else {
                                va.iter().zip(&vb).map(|(x, y)| x - y).collect()
                            };
                            Ok(EvalValue::Vector(out))
                        }
                        _ => Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires matching scalar or vector operands."), None)),
                    }
                }
            }
            "mul" => {
                if matches!(a, EvalValue::Dual(_, _)) || matches!(b, EvalValue::Dual(_, _)) {
                    path = "dual_cl001";
                    let (Some((da, dma)), Some((db, dmb))) = (lift_dual(&a), lift_dual(&b)) else {
                        return Err(CgrmError::new("ERR_DOMAIN", "Operator 'mul' requires scalars or scalar × vector.", None));
                    };
                    let dims = dims_add(dma, dmb).map_err(unit_mismatch)?;
                    da.mul(&db).map(|v| EvalValue::Dual(v, dims)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
                } else {
                    match (a, b) {
                        (EvalValue::Scalar(x, dma), EvalValue::Scalar(y, dmb)) => {
                            let res = x * y;
                            if !res.is_finite() {
                                return Err(CgrmError::new("ERR_DOMAIN", "Multiplication overflowed float64.", None));
                            }
                            Ok(EvalValue::Scalar(res, dims_add(dma, dmb).map_err(unit_mismatch)?))
                        }
                        (EvalValue::Scalar(s, _), EvalValue::Vector(v)) | (EvalValue::Vector(v), EvalValue::Scalar(s, _)) => {
                            path = "clifford_cl128";
                            let out: Vec<f64> = v.into_iter().map(|x| x * s).collect();
                            if !out.iter().all(|x| x.is_finite()) {
                                return Err(CgrmError::new("ERR_DOMAIN", "Scalar-vector multiplication overflowed.", None));
                            }
                            Ok(EvalValue::Vector(out))
                        }
                        _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'mul' requires scalars or scalar × vector.", None)),
                    }
                }
            }
            "div" => {
                if matches!(a, EvalValue::Dual(_, _)) || matches!(b, EvalValue::Dual(_, _)) {
                    path = "dual_cl001";
                    let (Some((da, dma)), Some((db, dmb))) = (lift_dual(&a), lift_dual(&b)) else {
                        return Err(CgrmError::new("ERR_DOMAIN", "Operator 'div' requires two scalars.", None));
                    };
                    let dims = dims_sub(dma, dmb).map_err(unit_mismatch)?;
                    da.div(&db).map(|v| EvalValue::Dual(v, dims)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
                } else {
                    match (a, b) {
                        (EvalValue::Scalar(x, dma), EvalValue::Scalar(y, dmb)) => {
                            if y == 0.0 {
                                return Err(CgrmError::new("ERR_DOMAIN", "Division by zero.", Some("Ensure divisor is non-zero.".into())));
                            }
                            let res = x / y;
                            if !res.is_finite() {
                                return Err(CgrmError::new("ERR_DOMAIN", "Division overflowed float64.", None));
                            }
                            Ok(EvalValue::Scalar(res, dims_sub(dma, dmb).map_err(unit_mismatch)?))
                        }
                        _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'div' requires two scalars.", None)),
                    }
                }
            }
            "pow" => {
                if matches!(a, EvalValue::Dual(_, _)) || matches!(b, EvalValue::Dual(_, _)) {
                    path = "dual_cl001";
                    let (Some((da, dma)), Some((db, dmb))) = (lift_dual(&a), lift_dual(&b)) else {
                        return Err(CgrmError::new("ERR_DOMAIN", "Operator 'pow' requires two scalars.", None));
                    };
                    if dmb != ZERO_DIMS {
                        return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", format!("Exponent in 'pow' must be dimensionless, got [{}].", format_dims(dmb)), None));
                    }
                    let out_d = if dma != ZERO_DIMS {
                        if db.uncertain() {
                            return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", "Uncertain exponent cannot be applied to a dimensional quantity.", None));
                        }
                        dims_scale(dma, db.val).map_err(|m| CgrmError::new("ERR_DIMENSION_MISMATCH", m, None))?
                    } else {
                        ZERO_DIMS
                    };
                    da.pow(&db).map(|v| EvalValue::Dual(v, out_d)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
                } else {
                    match (a, b) {
                        (EvalValue::Scalar(x, dma), EvalValue::Scalar(y, dmb)) => {
                            if dmb != ZERO_DIMS {
                                return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", format!("Exponent in 'pow' must be dimensionless, got [{}].", format_dims(dmb)), None));
                            }
                            let out_d = dims_scale(dma, y).map_err(|m| CgrmError::new("ERR_DIMENSION_MISMATCH", m, None))?;
                            let res = x.powf(y);
                            if !res.is_finite() {
                                return Err(CgrmError::new("ERR_DOMAIN", "Power operation produced a complex or non-finite value.", None));
                            }
                            Ok(EvalValue::Scalar(res, out_d))
                        }
                        _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'pow' requires two scalars.", None)),
                    }
                }
            }
            "and" | "or" => {
                let to_bool = |v: EvalValue| -> Result<bool, CgrmError> {
                    match v {
                        EvalValue::Bool(b) => Ok(b),
                        EvalValue::Dual(d, dm) => {
                            if dm != ZERO_DIMS { return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", format!("Logical '{op}' requires dimensionless operands."), None)); }
                            Ok(d.val != 0.0)
                        }
                        EvalValue::Scalar(x, dm) if x.is_finite() => {
                            if dm != ZERO_DIMS { return Err(CgrmError::new("ERR_DIMENSION_MISMATCH", format!("Logical '{op}' requires dimensionless operands."), None)); }
                            Ok(x != 0.0)
                        }
                        _ => Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires boolean or finite scalar."), None)),
                    }
                };
                let ba = to_bool(a)?;
                let bb = to_bool(b)?;
                Ok(EvalValue::Bool(if op == "and" { ba && bb } else { ba || bb }))
            }
            "eq" | "lt" | "gt" => {
                let to_f = |v: &EvalValue| -> Option<(f64, Dims)> {
                    match v {
                        EvalValue::Scalar(x, dm) if x.is_finite() => Some((*x, *dm)),
                        EvalValue::Dual(d, dm) if d.val.is_finite() => Some((d.val, *dm)),
                        _ => None,
                    }
                };
                let (Some((x, dma)), Some((y, dmb))) = (to_f(&a), to_f(&b)) else {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires two scalars."), None));
                };
                if dma != dmb {
                    return Err(CgrmError::new(
                        "ERR_DIMENSION_MISMATCH",
                        format!("Cannot compare incompatible SI dimensions [{}] and [{}].", format_dims(dma), format_dims(dmb)),
                        None,
                    ));
                }
                self.note_close_call(&a, &b);
                let res = match op {
                    "eq" => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()),
                    "lt" => x < y,
                    _ => x > y,
                };
                Ok(EvalValue::Bool(res))
            }
            _ => Err(CgrmError::new("ERR_INVALID_OP", format!("Unknown binary operator '{op}'."), None)),
        }?;
        if let Some(log) = trace_log {
            let step = log.len() + 1;
            log.push(json!({"step": step, "op": op, "path": path}));
        }
        Ok(res)
    }

    fn exec_state(&mut self, action: &str) -> Value {
        let t0 = Instant::now();
        match action {
            "stats" => {
                let w_norm = vec_norm(&self.model.w_fast_64);
                json!({
                    "ok": true,
                    "action": "stats",
                    "dim": self.model.dim,
                    "vault_size": self.model.vocab.len(),
                    "rotors_count": self.model.rotors.len(),
                    "scalar_count": self.model.scalar_store.len(),
                    "dynamic_triples_count": self.model.dynamic_triples.len(),
                    "w_fast_64_norm": round6(w_norm),
                    "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
                })
            }
            "list_entities" => {
                let scalars: serde_json::Map<String, Value> = self
                    .model
                    .scalar_store
                    .iter()
                    .map(|(k, (r, v))| (k.clone(), json!({"r": r, "value": v})))
                    .collect();
                let lists: serde_json::Map<String, Value> = self
                    .model
                    .list_store
                    .iter()
                    .map(|(k, (r, list))| (k.clone(), json!({"r": r, "n": list.items.len()})))
                    .collect();
                let mut rels: Vec<String> = self.model.known_relations().into_iter().collect();
                rels.sort();
                let sample: Vec<String> = self.model.vocab.iter().take(50).cloned().collect();
                json!({
                    "ok": true,
                    "action": "list_entities",
                    "scalars": scalars,
                    "lists": lists,
                    "session_entities": self.model.session_entities(),
                    "vault_total": self.model.vocab.len(),
                    "vault_sample": sample,
                    "relations": rels,
                    "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
                })
            }
            "clear" => {
                self.model.clear_dynamic_memory();
                json!({
                    "ok": true,
                    "action": "clear",
                    "message": "Dynamic session memory cleared; crystallized vault preserved.",
                    "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
                })
            }
            "verify" => self.model.verify_replay(),
            _ => err_resp(&CgrmError::new("ERR_INVALID_OP", format!("Unknown state action '{action}'."), None)),
        }
    }
}
