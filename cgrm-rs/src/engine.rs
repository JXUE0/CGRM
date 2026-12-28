//! Transport-agnostic execution engine for CGRM's 4-primitive contract in pure f64.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde_json::{json, Value};

use crate::dsl::{parse_dsl_program, DslExpr};
use crate::dual::DualNumber;
use crate::model::{
    dot_slice, mat_t_vec_mul, mat_vec_mul, normalize_vec, rotor_add_sub, round4, round6, vec_norm,
    wedge_norm, CgrmModel,
};
use crate::schema::{
    normalize_identifier, strip_accents, validate_command, AssertObject, AstExpr, CgrmCommand,
    CgrmError,
};
use crate::science::{
    codata_sigmas, compute_molar_mass_kg_per_mol, dims_add, dims_neg, dims_scale, dims_sqrt,
    dims_sub, format_dims, lookup_codata, Dims, GAUSS_LEGENDRE_16, ZERO_DIMS,
};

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
}

fn to_u32(val: &EvalValue, op: &str) -> Result<u32, CgrmError> {
    let EvalValue::Scalar(x, dims) = val else {
        return Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("Bitwise operator '{op}' requires an unsigned 32-bit integer operand."),
            None,
        ));
    };
    if *dims != ZERO_DIMS {
        return Err(CgrmError::new(
            "ERR_DIMENSION_MISMATCH",
            format!("Bitwise operator '{op}' requires a dimensionless u32 operand, got [{}].", format_dims(*dims)),
            None,
        ));
    }
    if !x.is_finite() || x.trunc() != *x || *x < 0.0 || *x > (u32::MAX as f64) {
        return Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("Bitwise operator '{op}' requires an integer in [0, 4294967295], got {x}."),
            Some("Pass exact unsigned 32-bit integers.".into()),
        ));
    }
    Ok(*x as u32)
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

fn err_resp(err: &CgrmError) -> Value {
    json!({
        "ok": false,
        "code": err.code,
        "error": err.to_llm_str()
    })
}

pub struct CgrmEngine {
    pub model: CgrmModel,
}

impl CgrmEngine {
    pub fn new(model: CgrmModel) -> Self {
        Self { model }
    }

    fn resolve_entity(&self, name: &str) -> Option<String> {
        if let Some(w) = self.model.resolve_word(name) {
            return Some(w);
        }
        if let Some(sc) = self.model.resolve_scalar_key(name) {
            return Some(sc);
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
        None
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
        let scalar_vars: HashSet<String> = self.model.scalar_store.keys().cloned().collect();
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
        err: Option<f64>,
        unit: Option<&str>,
    ) -> Value {
        match o {
            AssertObject::Scalar(v) => {
                let res = self.model.assert_scalar(s, r, v, err, unit, None);
                if !res["ok"].as_bool().unwrap_or(false) {
                    let e = CgrmError::new(
                        res["code"].as_str().unwrap_or("ERR_DOMAIN"),
                        res["message"].as_str().unwrap_or("Scalar error"),
                        res["hint"].as_str().map(|x| x.to_string()),
                    );
                    return err_resp(&e);
                }
                res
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
        for (sc_ent, (sc_rel, sc_val)) in &self.model.scalar_store {
            if (s == "?" || s == *sc_ent)
                && (r == "?" || r.eq_ignore_ascii_case(sc_rel))
                && o == "?"
            {
                add(sc_ent.clone(), sc_rel.clone(), json!(sc_val), 1.0, "scalar");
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
        for (k, v) in &self.model.scalar_err_store {
            sigmas.insert(k.clone(), *v);
        }
        sigmas
    }

    fn exec_eval(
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
            return self.exec_eval_dsl(src, repeat, t0, trace_log.as_mut());
        }
        let expr = expr.expect("validated either expr or code");
        let val = match self.eval_node(expr, false, trace_log.as_mut(), None) {
            Ok(v) => v,
            Err(e) => return err_resp(&e),
        };
        let dt_ms = round4(t0.elapsed().as_secs_f64() * 1000.0);

        let mut out = match val {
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
                let sigmas = self.merged_sigmas();
                let mut prop = d.propagate_json(&sigmas);
                if let Some(bname) = bind {
                    let v = prop["value"].as_f64().unwrap_or(0.0);
                    let e = prop["err_rss"].as_f64().unwrap_or(0.0);
                    let bres = self.model.assert_scalar(bname, "bound", v, Some(e), None, Some(dims));
                    prop["bound"] = bres["entity"].clone();
                }
                prop["ok"] = json!(true);
                prop["kind"] = json!("dual");
                if dims != ZERO_DIMS {
                    prop["unit"] = json!(format_dims(dims));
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
                if dims != ZERO_DIMS {
                    obj["unit"] = json!(format_dims(dims));
                }
                if let Some(bname) = bind {
                    let bres = self.model.assert_scalar(bname, "bound", x, None, None, Some(dims));
                    obj["bound"] = bres["entity"].clone();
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
        repeat: usize,
        t0: Instant,
        mut trace_log: Option<&mut Vec<Value>>,
    ) -> Value {
        let stmts = match parse_dsl_program(src) {
            Ok(s) => s,
            Err(e) => {
                return err_resp(&CgrmError::new(
                    "ERR_SYNTAX",
                    format!("DSL syntax error: {e}"),
                    Some("Use infix math/bitwise syntax with ';' or newlines.".into()),
                ));
            }
        };
        let mut last_val = EvalValue::Scalar(0.0, ZERO_DIMS);
        let mut last_is_bit = false;
        let mut bound_map = serde_json::Map::new();

        for iter_idx in 0..repeat {
            let mut loop_vars: HashMap<String, EvalValue> = HashMap::new();
            loop_vars.insert("i".into(), EvalValue::Scalar(iter_idx as f64, ZERO_DIMS));
            for stmt in &stmts {
                let val = match self.eval_dsl(&stmt.expr, false, trace_log.as_deref_mut(), Some(&loop_vars)) {
                    Ok(v) => v,
                    Err(e) => return err_resp(&e),
                };
                last_is_bit = is_bitwise_dsl(&stmt.expr);
                if let Some(target) = &stmt.target {
                    match &val {
                        EvalValue::Dual(d, dims) => {
                            let sigmas = self.merged_sigmas();
                            let prop = d.propagate_json(&sigmas);
                            let v = prop["value"].as_f64().unwrap_or(0.0);
                            let e = prop["err_rss"].as_f64().unwrap_or(0.0);
                            self.model.assert_scalar(target, "bound", v, Some(e), None, Some(*dims));
                            if *dims != ZERO_DIMS {
                                bound_map.insert(target.clone(), json!({"value": v, "err_rss": e, "unit": format_dims(*dims)}));
                            } else {
                                bound_map.insert(target.clone(), json!({"value": v, "err_rss": e}));
                            }
                        }
                        EvalValue::Scalar(x, dims) => {
                            self.model.assert_scalar(target, "bound", *x, None, None, Some(*dims));
                            if last_is_bit {
                                bound_map.insert(target.clone(), json!(format!("0x{:08x}", (*x as u64 & 0xFFFF_FFFF) as u32)));
                            } else if *dims != ZERO_DIMS {
                                bound_map.insert(target.clone(), json!({"value": x, "unit": format_dims(*dims)}));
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
        let mut out = match last_val {
            EvalValue::Dual(d, dims) => {
                let sigmas = self.merged_sigmas();
                let mut prop = d.propagate_json(&sigmas);
                prop["ok"] = json!(true);
                prop["kind"] = json!("dual");
                if dims != ZERO_DIMS {
                    prop["unit"] = json!(format_dims(dims));
                }
                prop["latency_ms"] = json!(dt_ms);
                prop
            }
            EvalValue::Bool(b) => json!({ "ok": true, "kind": "bool", "value": b, "latency_ms": dt_ms }),
            EvalValue::Scalar(x, dims) => {
                let mut obj = json!({ "ok": true, "kind": "scalar", "value": x, "latency_ms": dt_ms });
                if dims != ZERO_DIMS {
                    obj["unit"] = json!(format_dims(dims));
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
        match node {
            DslExpr::Ast(a) => self.eval_node(a, prefer_vector, trace_log, local_vars),
            DslExpr::MolarMass { formula } => {
                let mass_si = compute_molar_mass_kg_per_mol(formula)
                    .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))?;
                Ok(EvalValue::Scalar(mass_si, [0, 1, 0, 0, 0, -1, 0]))
            }
            DslExpr::Solve { expr, var, x0 } => self.eval_solve(expr, var, x0, local_vars),
            DslExpr::Integrate { expr, var, a, b } => self.eval_integrate(expr, var, a, b, local_vars),
            DslExpr::IndexedVar { base, index } => {
                let iv = self.eval_dsl(index, false, None, local_vars)?;
                let EvalValue::Scalar(idx_f, idx_dims) = iv else {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Index for '{base}[...]' must be an integer."), None));
                };
                if idx_dims != ZERO_DIMS || !idx_f.is_finite() || idx_f.trunc() != idx_f || idx_f < 0.0 {
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Index for '{base}[...]' must be a dimensionless >= 0 integer."), None));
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
        }
    }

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
        for _ in 0..64 {
            let mut vars = local_vars.cloned().unwrap_or_default();
            vars.insert(var.to_string(), EvalValue::Dual(DualNumber::variable(&solve_key, x), ZERO_DIMS));
            let (fx, dfx) = match self.eval_dsl(expr, false, None, Some(&vars))? {
                EvalValue::Dual(dn, _) => (dn.val, *dn.partials.get(&solve_key).unwrap_or(&0.0)),
                EvalValue::Scalar(v, _) => (v, 0.0),
                _ => return Err(CgrmError::new("ERR_DOMAIN", "solve() expression must evaluate to a scalar.", None)),
            };
            if fx.abs() < 1e-13 {
                return Ok(EvalValue::Scalar(x, ZERO_DIMS));
            }
            if dfx.abs() < 1e-15 || !dfx.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", format!("solve() zero or non-finite derivative at {var}={x}."), None));
            }
            let step = fx / dfx;
            let x_next = x - step;
            if !x_next.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", "solve() diverged to a non-finite value.", None));
            }
            x = x_next;
            if step.abs() <= 1e-13 * x.abs().max(1.0) {
                return Ok(EvalValue::Scalar(x, ZERO_DIMS));
            }
        }
        Err(CgrmError::new("ERR_DOMAIN", format!("solve() did not converge within 64 iterations (last {var}={x})."), None))
    }

    fn eval_integrate(
        &self,
        expr: &DslExpr,
        var: &str,
        a_expr: &DslExpr,
        b_expr: &DslExpr,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        let fa = match self.eval_dsl(a_expr, false, None, local_vars)? {
            EvalValue::Scalar(v, d) if d == ZERO_DIMS => v,
            EvalValue::Dual(dn, d) if d == ZERO_DIMS => dn.val,
            _ => return Err(CgrmError::new("ERR_DOMAIN", "integrate() lower bound must be a dimensionless scalar.", None)),
        };
        let fb = match self.eval_dsl(b_expr, false, None, local_vars)? {
            EvalValue::Scalar(v, d) if d == ZERO_DIMS => v,
            EvalValue::Dual(dn, d) if d == ZERO_DIMS => dn.val,
            _ => return Err(CgrmError::new("ERR_DOMAIN", "integrate() upper bound must be a dimensionless scalar.", None)),
        };
        if fa == fb {
            return Ok(EvalValue::Scalar(0.0, ZERO_DIMS));
        }
        let panels = 8usize;
        let h = (fb - fa) / (panels as f64);
        let mut total = 0.0;
        let mut vars = local_vars.cloned().unwrap_or_default();
        for p in 0..panels {
            let x_lo = fa + (p as f64) * h;
            let mid = x_lo + 0.5 * h;
            let half = 0.5 * h;
            let mut panel_sum = 0.0;
            for (xi, wi) in GAUSS_LEGENDRE_16 {
                vars.insert(var.to_string(), EvalValue::Scalar(mid + half * xi, ZERO_DIMS));
                let yv = match self.eval_dsl(expr, false, None, Some(&vars))? {
                    EvalValue::Scalar(v, _) => v,
                    EvalValue::Dual(dn, _) => dn.val,
                    _ => return Err(CgrmError::new("ERR_DOMAIN", "integrate() integrand must evaluate to a scalar.", None)),
                };
                panel_sum += wi * yv;
            }
            total += half * panel_sum;
        }
        if !total.is_finite() {
            return Err(CgrmError::new("ERR_DOMAIN", "integrate() produced a non-finite result.", None));
        }
        Ok(EvalValue::Scalar(total, ZERO_DIMS))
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
        let canon = self
            .resolve_entity(name)
            .unwrap_or_else(|| name.to_lowercase());
        if prefer_vector {
            if let Some(sl) = self.model.vec_slice(&canon) {
                return Ok(EvalValue::Vector(sl.to_vec()));
            }
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("Variable '{name}' is a scalar, not a Clifford vector in vault."),
                Some("Use an entity present in vault for dot/wedge/geo.".into()),
            ));
        }
        if let Some((_, val)) = self.model.scalar_store.get(&canon) {
            let dims = self.model.scalar_dims_store.get(&canon).copied().unwrap_or(ZERO_DIMS);
            if self.model.scalar_err_store.contains_key(&canon) {
                return Ok(EvalValue::Dual(DualNumber::variable(&canon, *val), dims));
            }
            return Ok(EvalValue::Scalar(*val, dims));
        }
        if let Some(c) = lookup_codata(name) {
            if c.err > 0.0 {
                return Ok(EvalValue::Dual(DualNumber::variable(name, c.value), c.dims));
            }
            return Ok(EvalValue::Scalar(c.value, c.dims));
        }
        if let Some(sl) = self.model.vec_slice(&canon) {
            return Ok(EvalValue::Vector(sl.to_vec()));
        }
        Err(CgrmError::new(
            "ERR_DOMAIN",
            format!("Variable '{name}' is not defined."),
            Some("Declare it first with assert.".into()),
        ))
    }

    fn eval_node(
        &self,
        node: &AstExpr,
        prefer_vector: bool,
        mut trace_log: Option<&mut Vec<Value>>,
        local_vars: Option<&HashMap<String, EvalValue>>,
    ) -> Result<EvalValue, CgrmError> {
        match node {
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
        }
    }

    fn apply_unary(&self, op: &str, a: EvalValue, trace_log: Option<&mut Vec<Value>>) -> Result<EvalValue, CgrmError> {
        let path = match &a {
            EvalValue::Dual(_, _) => "dual_cl001",
            EvalValue::Vector(_) | EvalValue::Multivector(_) => "clifford_cl128",
            _ if op == "bit_not" => "bitwise_u32",
            _ => "scalar_f64",
        };
        let res = match op {
            "neg" => match a {
                EvalValue::Dual(d, da) => Ok(EvalValue::Dual(d.neg(), da)),
                EvalValue::Scalar(x, da) => Ok(EvalValue::Scalar(-x, da)),
                EvalValue::Vector(v) => Ok(EvalValue::Vector(v.into_iter().map(|x| -x).collect())),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'neg' requires scalar or vector.", None)),
            },
            "abs" => match a {
                EvalValue::Dual(d, da) => d.abs().map(|r| EvalValue::Dual(r, da)).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None)),
                EvalValue::Scalar(x, da) => Ok(EvalValue::Scalar(x.abs(), da)),
                EvalValue::Vector(v) => Ok(EvalValue::Scalar(vec_norm(&v), ZERO_DIMS)),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'abs' requires scalar or vector.", None)),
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
                    Ok(EvalValue::Scalar(1.0 / x, dims_neg(da)))
                }
                EvalValue::Vector(v) => {
                    let n2 = dot_slice(&v, &v);
                    if n2 == 0.0 || !n2.is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", "Zero-norm or non-finite vector cannot be inverted.", None));
                    }
                    Ok(EvalValue::Vector(v.into_iter().map(|x| x / n2).collect()))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'inv' requires scalar or vector.", None)),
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
                                None,
                            ));
                        }
                        ZERO_DIMS
                    };
                    let r = match op {
                        "sqrt" => d.sqrt(),
                        "sin" => d.sin(),
                        "cos" => d.cos(),
                        "tan" => d.tan(),
                        "exp" => d.exp(),
                        "log10" => d.log10(),
                        _ => d.log(),
                    };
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
                                None,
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

        let lift_dual = |v: &EvalValue| -> Option<(DualNumber, Dims)> {
            match v {
                EvalValue::Dual(d, dm) => Some((d.clone(), *dm)),
                EvalValue::Scalar(x, dm) => Some((DualNumber::constant(*x), *dm)),
                _ => None,
            }
        };

        let mut path = "scalar_f64";
        let res = match op {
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
            "add" | "sub" => {
                if matches!(a, EvalValue::Dual(_, _)) || matches!(b, EvalValue::Dual(_, _)) {
                    path = "dual_cl001";
                    let (Some((da, dma)), Some((db, dmb))) = (lift_dual(&a), lift_dual(&b)) else {
                        return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires matching operands."), None));
                    };
                    if dma != dmb {
                        return Err(CgrmError::new(
                            "ERR_DIMENSION_MISMATCH",
                            format!("Cannot {op} incompatible SI dimensions [{}] and [{}].", format_dims(dma), format_dims(dmb)),
                            None,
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
                                    None,
                                ));
                            }
                            let direct = if op == "sub" { x - y } else { x + y };
                            let max_mag = x.abs().max(y.abs()).max(1.0);
                            path = if max_mag > 1e6 || direct.abs() < 1e-3 * max_mag { "ieee754_f64_fallback" } else { "rotor_cl20" };
                            rotor_add_sub(x, y, op == "sub")
                                .map(|v| EvalValue::Scalar(v, dma))
                                .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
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
                    da.mul(&db).map(|v| EvalValue::Dual(v, dims_add(dma, dmb))).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
                } else {
                    match (a, b) {
                        (EvalValue::Scalar(x, dma), EvalValue::Scalar(y, dmb)) => {
                            let res = x * y;
                            if !res.is_finite() {
                                return Err(CgrmError::new("ERR_DOMAIN", "Multiplication overflowed float64.", None));
                            }
                            Ok(EvalValue::Scalar(res, dims_add(dma, dmb)))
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
                    da.div(&db).map(|v| EvalValue::Dual(v, dims_sub(dma, dmb))).map_err(|m| CgrmError::new("ERR_DOMAIN", m, None))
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
                            Ok(EvalValue::Scalar(res, dims_sub(dma, dmb)))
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
                        if !db.partials.is_empty() {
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
                                return Err(CgrmError::new("ERR_DOMAIN", "Power operation produced complex or non-finite value.", None));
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
                    return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires two finite scalars."), None));
                };
                if dma != dmb {
                    return Err(CgrmError::new(
                        "ERR_DIMENSION_MISMATCH",
                        format!("Cannot compare incompatible SI dimensions [{}] and [{}].", format_dims(dma), format_dims(dmb)),
                        None,
                    ));
                }
                let res = match op {
                    "eq" => (x - y).abs() <= (1e-9 * x.abs().max(y.abs())).max(1e-12),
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
                let mut rels: Vec<String> = self.model.known_relations().into_iter().collect();
                rels.sort();
                let sample: Vec<String> = self.model.vocab.iter().take(50).cloned().collect();
                json!({
                    "ok": true,
                    "action": "list_entities",
                    "scalars": scalars,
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
