//! First-order multi-variable Clifford dual numbers Cl(0,0,1) in pure f64: exact derivatives, and the uncertainty
//! they give.
//!
//! The derivatives give the exact standard uncertainty of a formula that is linear in its inputs. A result of any
//! other formula also carries a `curve`, the steps that led to it, so that `spread.rs` can check that uncertainty
//! and replace it where the formula bends within the err of its inputs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::spread::{measure, rename, root_sum_squares, Arg, Curve, Effort, NoSpread, Renamed, Spread};
use crate::{special, stats};

#[derive(Debug, Clone, Default)]
pub struct DualNumber {
    pub val: f64,
    pub partials: BTreeMap<String, f64>,
    /// `None` if the value is a linear function of its sources.
    pub curve: Option<Arc<Curve>>,
    /// Rounding error so far, roughly.
    pub noise: f64,
}

/// Declared name behind a source of uncertainty: point 3 of list x is the source `x[3]`.
pub fn source_name(key: &str) -> &str {
    key.split('[').next().unwrap_or(key)
}

fn check_finite(val: f64, partials: &BTreeMap<String, f64>, op: &str) -> Result<(), String> {
    if !val.is_finite() {
        return Err(format!("Dual '{op}' produced a non-finite nominal value."));
    }
    for (k, g) in partials {
        if !g.is_finite() {
            return Err(format!("Dual '{op}' produced a non-finite derivative for '{k}'."));
        }
    }
    Ok(())
}

fn scaled(partials: &BTreeMap<String, f64>, factor: f64) -> BTreeMap<String, f64> {
    partials.iter().map(|(k, g)| (k.clone(), factor * g)).filter(|(_, g)| *g != 0.0).collect()
}

/// Functions of one number, by name. The name lives as long as the program, so that a `Curve` can keep it.
const FUNCTIONS: &[&str] = &[
    "sqrt", "sin", "cos", "tan", "exp", "log", "log10", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh",
    "atanh", "gamma", "erf", "erfc",
];

/// What a result says about its uncertainty.
#[derive(Debug, Clone)]
pub struct Uncertainty {
    pub err_rss: f64,
    pub err_max: Option<f64>,
    pub error_budget: BTreeMap<String, f64>,
    /// Present where the first-order uncertainty does not describe the result.
    pub spread: Option<Spread>,
    /// The calculation was too long to check the first-order uncertainty.
    pub unchecked: bool,
}

impl DualNumber {
    pub fn constant(val: f64) -> Self {
        Self { val, ..Self::default() }
    }

    pub fn variable(name: &str, val: f64) -> Self {
        Self::linear(val, BTreeMap::from([(name.to_string(), 1.0)]))
    }

    /// A value that is a linear function of its sources.
    pub fn linear(val: f64, partials: BTreeMap<String, f64>) -> Self {
        Self { val, partials, ..Self::default() }
    }

    /// Depends on something measured, even where the derivative is zero.
    pub fn uncertain(&self) -> bool {
        !self.partials.is_empty() || self.curve.is_some()
    }

    /// Everything the value depends on.
    pub fn sources(&self) -> BTreeSet<&String> {
        self.partials.keys().chain(self.curve.iter().flat_map(|c| c.sources())).collect()
    }

    /// Give other names to the sources; `done` is shared by values that share steps.
    pub fn rename(&mut self, names: &BTreeMap<String, String>, done: &mut Renamed) {
        for (old, new) in names {
            if let Some(g) = self.partials.remove(old) {
                self.partials.insert(new.clone(), g);
            }
        }
        if let Some(curve) = &self.curve {
            self.curve = Some(rename(curve, names, done));
        }
    }

    // --- How a result remembers where it comes from ---

    fn node(&self) -> Arg {
        match &self.curve {
            Some(curve) => Arg::Step(curve.clone()),
            None if self.partials.is_empty() => Arg::Number(self.val),
            None => Arg::Step(Curve::leaf(self.val, &self.partials)),
        }
    }

    /// Result of the function `op` with value `val` and derivative `slope` at this point.
    fn chain(&self, val: f64, slope: f64, op: &'static str) -> Result<Self, String> {
        if !self.uncertain() {
            return if val.is_finite() { Ok(Self::constant(val)) } else { Err(format!("{op}() overflows float64.")) };
        }
        let partials = scaled(&self.partials, slope);
        check_finite(val, &partials, op)?;
        let curve = Some(Curve::step(op, vec![self.node()], Vec::new(), 0.0));
        Ok(Self { val, partials, curve, noise: slope.abs() * self.noise + f64::EPSILON * val.abs() })
    }

    /// Result of an operator on two numbers, with its derivative with respect to each of them.
    fn join(&self, b: &Self, val: f64, da: f64, db: f64, op: &'static str) -> Result<Self, String> {
        let mut partials = BTreeMap::new();
        for k in self.partials.keys().chain(b.partials.keys()) {
            let ga = self.partials.get(k).copied().unwrap_or(0.0);
            let gb = b.partials.get(k).copied().unwrap_or(0.0);
            partials.insert(k.clone(), da * ga + db * gb);
        }
        partials.retain(|_, g| *g != 0.0);
        check_finite(val, &partials, op)?;
        let uncertain = self.uncertain() || b.uncertain();
        let curve = uncertain.then(|| Curve::step(op, vec![self.node(), b.node()], Vec::new(), 0.0));
        let noise = da.abs() * self.noise + db.abs() * b.noise + f64::EPSILON * val.abs();
        Ok(Self { val, partials, curve, noise })
    }

    /// `val` as a linear combination of numbers, up to a constant.
    pub fn combine<'a>(val: f64, terms: impl IntoIterator<Item = (f64, &'a Self)>, op: &str) -> Result<Self, String> {
        let terms: Vec<(f64, &Self)> = terms.into_iter().collect();
        let gather = |terms: &mut dyn Iterator<Item = &(f64, &'a Self)>| -> BTreeMap<String, f64> {
            let mut by_source: BTreeMap<&String, Vec<f64>> = BTreeMap::new();
            for (c, x) in terms {
                for (k, g) in &x.partials {
                    by_source.entry(k).or_default().push(c * g);
                }
            }
            by_source.into_iter().map(|(k, t)| (k.clone(), stats::sum(t))).filter(|(_, g)| *g != 0.0).collect()
        };
        let partials = gather(&mut terms.iter());
        check_finite(val, &partials, op)?;
        let (mut args, mut factors, mut nominal) = (Vec::new(), Vec::new(), Vec::new());
        for (c, x) in terms.iter().filter(|(c, _)| *c != 0.0) {
            if let Some(curve) = &x.curve {
                args.push(Arg::Step(curve.clone()));
                factors.push(*c);
                nominal.push(c * x.val);
            }
        }
        let mut curve = None;
        if !args.is_empty() {
            let straight = gather(&mut terms.iter().filter(|(_, x)| x.curve.is_none()));
            if !straight.is_empty() {
                args.push(Arg::Step(Curve::leaf(0.0, &straight)));
                factors.push(1.0);
            }
            curve = Some(Curve::step("linear", args, factors, val - stats::sum(nominal)));
        }
        let noise = terms.iter().map(|(c, x)| c.abs() * x.noise).sum::<f64>() + f64::EPSILON * val.abs();
        Ok(Self { val, partials, curve, noise })
    }

    /// Function of a whole list, such as the median, with its derivative with respect to each point.
    pub fn of_list(op: &'static str, val: f64, slopes: &[f64], items: &[Self], divisor: f64) -> Result<Self, String> {
        let mut out = Self::combine(val, slopes.iter().copied().zip(items), op)?;
        out.curve = None;
        if items.iter().any(|x| x.uncertain()) {
            out.curve = Some(Curve::step(op, items.iter().map(|x| x.node()).collect(), Vec::new(), divisor));
        }
        Ok(out)
    }

    /// Solution of `residual` = 0 for the variable `key`: dx/dp = -(df/dp) / (df/dx).
    pub fn root(key: &str, at: f64, residual: &Self) -> Result<Self, String> {
        let mut partials = residual.partials.clone();
        let slope = partials.remove(key).unwrap_or(0.0);
        if residual.sources().iter().all(|k| *k == key) {
            return Ok(Self::constant(at));
        }
        if slope == 0.0 {
            return Err("solve() cannot propagate uncertainty: zero derivative at the root.".into());
        }
        partials.values_mut().for_each(|g| *g = -*g / slope);
        check_finite(at, &partials, "solve")?;
        let curve = residual.curve.as_ref().map(|c| Curve::solve(key, at, &partials, slope, c.clone()));
        Ok(Self { val: at, partials, curve, noise: residual.noise / slope.abs() + 4.0 * f64::EPSILON * at.abs() })
    }

    // --- Functions of one number ---

    pub fn neg(&self) -> Result<Self, String> {
        self.scale(-1.0, -self.val, "neg")
    }

    /// Product with a number without uncertainty; `val` is the product, rounded once.
    pub fn scale(&self, factor: f64, val: f64, op: &str) -> Result<Self, String> {
        let partials = scaled(&self.partials, factor);
        check_finite(val, &partials, op)?;
        let curve = self.curve.as_ref().filter(|_| factor != 0.0);
        let curve = curve.map(|c| Curve::step("linear", vec![Arg::Step(c.clone())], vec![factor], val - factor * self.val));
        Ok(Self { val, partials, curve, noise: factor.abs() * self.noise + f64::EPSILON * val.abs() })
    }

    pub fn abs(&self) -> Result<Self, String> {
        // At 0 the slope is -1 on one side and 1 on the other, and 0 on average.
        let slope = if self.val == 0.0 { 0.0 } else { self.val.signum() };
        self.chain(self.val.abs(), slope, "abs")
    }

    pub fn inv(&self) -> Result<Self, String> {
        if self.val == 0.0 {
            return Err("Division by zero in inv(0).".into());
        }
        Self::constant(1.0).join(self, 1.0 / self.val, 0.0, -1.0 / (self.val * self.val), "div")
    }

    /// Value where the derivative is infinite. It has no uncertainty unless the argument stays on one side.
    fn edge(&self, val: f64, op: &'static str, place: &str) -> Result<Self, String> {
        if self.partials.is_empty() {
            return self.chain(val, 0.0, op);
        }
        Err(format!("{op}() derivative is infinite at {place} for uncertain values."))
    }

    /// Function of one dimensionless number (`sqrt` also takes units), by name; `None` if there is no such function.
    pub fn function(&self, name: &str) -> Option<Result<Self, String>> {
        let op = *FUNCTIONS.iter().find(|f| **f == name)?;
        let x = self.val;
        let square_cosine = (1.0 - x) * (1.0 + x);
        let positive = |f: &dyn Fn() -> Result<Self, String>| {
            if x <= 0.0 { Err(format!("{op}() requires a strictly positive operand.")) } else { f() }
        };
        Some(match op {
            "sqrt" if x < 0.0 => Err("sqrt() requires a non-negative operand.".into()),
            "sqrt" if x == 0.0 => self.edge(0.0, op, "0"),
            "sqrt" => self.chain(x.sqrt(), 0.5 / x.sqrt(), op),
            "sin" => self.chain(x.sin(), x.cos(), op),
            "cos" => self.chain(x.cos(), -x.sin(), op),
            "tan" if x.cos().abs() < 1e-15 => Err("tan() singularity near pi/2 + k*pi.".into()),
            "tan" => self.chain(x.tan(), 1.0 / (x.cos() * x.cos()), op),
            "exp" => self.chain(x.exp(), x.exp(), op),
            "log" => positive(&|| self.chain(x.ln(), 1.0 / x, op)),
            "log10" => positive(&|| self.chain(x.log10(), 1.0 / (x * std::f64::consts::LN_10), op)),
            "asin" | "acos" => {
                let (val, sign) = if op == "asin" { (x.asin(), 1.0) } else { (x.acos(), -1.0) };
                if x.abs() > 1.0 {
                    Err(format!("{op}() requires an operand between -1 and 1, got {x:?}."))
                } else if x.abs() == 1.0 {
                    self.edge(val, op, "-1 and 1")
                } else {
                    self.chain(val, sign / square_cosine.sqrt(), op)
                }
            }
            "atan" => {
                let h = 1f64.hypot(x);
                self.chain(x.atan(), 1.0 / h / h, op)
            }
            "sinh" => self.chain(x.sinh(), x.cosh(), op),
            "cosh" => self.chain(x.cosh(), x.sinh(), op),
            "tanh" => {
                let sech = 1.0 / x.cosh();
                self.chain(x.tanh(), sech * sech, op)
            }
            "asinh" => self.chain(special::asinh(x), 1.0 / 1f64.hypot(x), op),
            "acosh" if x < 1.0 => Err(format!("acosh() requires an operand of at least 1, got {x:?}.")),
            "acosh" if x == 1.0 => self.edge(0.0, op, "1"),
            "acosh" => self.chain(special::acosh(x), 1.0 / ((x - 1.0).sqrt() * (x + 1.0).sqrt()), op),
            "atanh" if x.abs() >= 1.0 => Err(format!("atanh() requires an operand strictly between -1 and 1, got {x:?}.")),
            "atanh" => self.chain(special::atanh(x), 1.0 / square_cosine, op),
            "gamma" => special::gamma(x).and_then(|val| {
                let slope = if self.uncertain() { val * special::digamma(x) } else { 0.0 };
                self.chain(val, slope, op)
            }),
            "erf" => self.chain(special::erf(x), std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp(), op),
            _ => self.chain(special::erfc(x), -std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp(), op),
        })
    }

    // --- Operators on two numbers ---

    /// Angle of the point (x, self), in radians from -pi to pi.
    pub fn atan2(&self, x: &Self) -> Result<Self, String> {
        if self.val == 0.0 && x.val == 0.0 {
            return Err("atan2(0, 0) has no defined angle.".into());
        }
        let h = self.val.hypot(x.val);
        self.join(x, self.val.atan2(x.val), x.val / h / h, -(self.val / h / h), "atan2")
    }

    /// The smaller ("min") or larger ("max") of two numbers.
    pub fn pick(&self, b: &Self, op: &str) -> Result<Self, String> {
        let op = if op == "min" { "min" } else { "max" };
        if self.val == b.val && self.partials != b.partials {
            return self.join(b, self.val, 0.5, 0.5, op); // the slope is that of one or the other
        }
        let take_self = if op == "min" { self.val <= b.val } else { self.val >= b.val };
        let (val, da, db) = if take_self { (self.val, 1.0, 0.0) } else { (b.val, 0.0, 1.0) };
        self.join(b, val, da, db, op)
    }

    fn plus(&self, b: &Self, sign: f64, op: &str) -> Result<Self, String> {
        let val = self.val + sign * b.val;
        if self.curve.is_some() || b.curve.is_some() {
            return Self::combine(val, [(1.0, self), (sign, b)], op);
        }
        let mut partials = self.partials.clone();
        for (k, g) in &b.partials {
            *partials.entry(k.clone()).or_insert(0.0) += sign * g;
        }
        partials.retain(|_, g| *g != 0.0);
        check_finite(val, &partials, op)?;
        Ok(Self { val, partials, curve: None, noise: self.noise + b.noise + f64::EPSILON * val.abs() })
    }

    pub fn add(&self, b: &Self) -> Result<Self, String> {
        self.plus(b, 1.0, "add")
    }

    pub fn sub(&self, b: &Self) -> Result<Self, String> {
        self.plus(b, -1.0, "sub")
    }

    pub fn mul(&self, b: &Self) -> Result<Self, String> {
        let val = self.val * b.val;
        if !b.uncertain() {
            return self.scale(b.val, val, "mul");
        }
        if !self.uncertain() {
            return b.scale(self.val, val, "mul");
        }
        self.join(b, val, b.val, self.val, "mul")
    }

    pub fn div(&self, b: &Self) -> Result<Self, String> {
        if b.val == 0.0 {
            return Err("Division by zero.".into());
        }
        let val = self.val / b.val;
        if !b.uncertain() {
            return self.scale(1.0 / b.val, val, "div");
        }
        self.join(b, val, 1.0 / b.val, -val / b.val, "div")
    }

    pub fn pow(&self, b: &Self) -> Result<Self, String> {
        let val = self.val.powf(b.val);
        if !val.is_finite() {
            return Err("Power operation produced a complex or non-finite value.".into());
        }
        if !b.uncertain() {
            if b.val == 0.0 || !self.uncertain() {
                return Ok(Self::constant(val));
            }
            if b.val == 1.0 {
                return Ok(self.clone());
            }
            if self.val == 0.0 && b.val < 1.0 && !self.partials.is_empty() {
                return Err("Derivative of 0^c is undefined for c < 1.".into());
            }
            let slope = if self.val == 0.0 { 0.0 } else { b.val * self.val.powf(b.val - 1.0) };
            return self.join(b, val, slope, 0.0, "pow");
        }
        if self.val <= 0.0 {
            return Err("Uncertain exponent requires a strictly positive base.".into());
        }
        self.join(b, val, val * (b.val / self.val), val * self.val.ln(), "pow")
    }

    // --- Uncertainty ---

    /// Root sum of squares of derivative times err: exact for a linear formula.
    pub fn first_order(&self, sigmas: &HashMap<String, f64>) -> f64 {
        self.partials.iter().fold(0.0f64, |acc, (k, g)| acc.hypot(g * sigmas.get(k).copied().unwrap_or(0.0)))
    }

    /// The spread of the result where the first-order uncertainty does not describe it.
    pub fn spread(&self, sigmas: &HashMap<String, f64>, effort: &Effort) -> Result<Option<Spread>, NoSpread> {
        match &self.curve {
            Some(curve) => measure(curve, self.val, &self.partials, sigmas, self.noise, effort),
            None => Ok(None),
        }
    }

    /// Standard uncertainty, worst case and what each variable adds to it.
    ///
    /// They are first-order, and exact for a linear formula. Where the formula bends within the err of its inputs
    /// they come from its spread. An error means that the result has no useful err.
    pub fn uncertainty(&self, sigmas: &HashMap<String, f64>, effort: &Effort) -> Result<Uncertainty, String> {
        let (spread, unchecked) = match self.spread(sigmas, effort) {
            Ok(spread) => (spread, false),
            Err(NoSpread::TooLong) => (None, true),
            Err(NoSpread::Useless(message)) => return Err(message),
        };
        if let Some(found) = spread {
            return Ok(Uncertainty {
                err_rss: found.err,
                err_max: found.err_max,
                error_budget: found.budget.clone(),
                spread: Some(found),
                unchecked,
            });
        }
        let mut error_budget: BTreeMap<String, f64> = BTreeMap::new();
        let (mut contribs, mut err_max) = (Vec::new(), 0.0);
        for (var, g) in &self.partials {
            let contrib = (g * sigmas.get(var).copied().unwrap_or(0.0)).abs();
            let share = error_budget.entry(source_name(var).to_string());
            share.and_modify(|total| *total = total.hypot(contrib)).or_insert(contrib);
            contribs.push(contrib);
            err_max += contrib;
        }
        Ok(Uncertainty { err_rss: root_sum_squares(&contribs), err_max: Some(err_max), error_budget, spread: None, unchecked })
    }

    /// The points of a list share one entry of the budget and are left out of `partials`.
    pub fn to_json(&self, found: &Uncertainty) -> Value {
        let partials: Map<String, Value> =
            self.partials.iter().filter(|(k, _)| !k.contains('[')).map(|(k, g)| (k.clone(), json!(g))).collect();
        let mut out = json!({
            "value": self.val,
            "err_rss": found.err_rss,
            "err_max": found.err_max,
            "rel_err": if self.val != 0.0 { json!(found.err_rss / self.val.abs()) } else { Value::Null },
            "partials": partials,
            "error_budget": found.error_budget
        });
        if let Some(spread) = &found.spread {
            out["nonlinear"] = spread.to_json();
        }
        out
    }
}

impl Spread {
    pub fn to_json(&self) -> Value {
        let mut out = json!({ "interval_95": [self.interval.0, self.interval.1] });
        if !self.heavy {
            out["mean"] = json!(self.mean);
        }
        out
    }
}
