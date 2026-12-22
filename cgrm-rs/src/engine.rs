//! Transport-agnostic execution engine for CGRM's 4-primitive contract in pure f64.

use std::collections::HashSet;
use std::time::Instant;

use serde_json::{json, Value};

use crate::model::{
    dot_slice, mat_t_vec_mul, mat_vec_mul, normalize_vec, rotor_add_sub, round4, round6, vec_norm,
    wedge_norm, CgrmModel,
};
use crate::schema::{
    normalize_identifier, strip_accents, validate_command, AssertObject, AstExpr, CgrmCommand,
    CgrmError,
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
    Scalar(f64),
    Bool(bool),
    Vector(Vec<f64>),
    Multivector(Multivector),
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
            CgrmCommand::Assert { s, r, o, w } => self.exec_assert(&s, &r, o, w),
            CgrmCommand::Query { s, r, o, top_k } => self.exec_query(&s, &r, &o, top_k),
            CgrmCommand::Eval { expr } => self.exec_eval(&expr),
            CgrmCommand::State { action } => self.exec_state(&action),
        }
    }

    fn exec_assert(&mut self, s: &str, r: &str, o: AssertObject, w: f64) -> Value {
        match o {
            AssertObject::Scalar(v) => {
                let res = self.model.assert_scalar(s, r, v);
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

    fn exec_eval(&self, expr: &AstExpr) -> Value {
        let t0 = Instant::now();
        let val = match self.eval_node(expr, false) {
            Ok(v) => v,
            Err(e) => return err_resp(&e),
        };
        let dt_ms = round4(t0.elapsed().as_secs_f64() * 1000.0);

        match val {
            EvalValue::Bool(b) => json!({ "ok": true, "kind": "bool", "value": b, "latency_ms": dt_ms }),
            EvalValue::Scalar(x) => {
                if !x.is_finite() {
                    return err_resp(&CgrmError::new(
                        "ERR_DOMAIN",
                        "Evaluation produced a non-finite float64 result.",
                        None,
                    ));
                }
                json!({ "ok": true, "kind": "scalar", "value": x, "latency_ms": dt_ms })
            }
            EvalValue::Multivector(mv) => match mv.to_json() {
                Ok(v) => json!({ "ok": true, "kind": "multivector", "value": v, "latency_ms": dt_ms }),
                Err(e) => err_resp(&e),
            },
            EvalValue::Vector(v) => {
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
        }
    }

    fn lookup_var(&self, name: &str, prefer_vector: bool) -> Result<EvalValue, CgrmError> {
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
            return Ok(EvalValue::Scalar(*val));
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

    fn eval_node(&self, node: &AstExpr, prefer_vector: bool) -> Result<EvalValue, CgrmError> {
        match node {
            AstExpr::Num { v } => Ok(EvalValue::Scalar(*v)),
            AstExpr::Var { name } => self.lookup_var(name, prefer_vector),
            AstExpr::Un { op, a } => self.eval_unary(op, a, prefer_vector),
            AstExpr::Bin { op, a, b } => self.eval_binary(op, a, b, prefer_vector),
        }
    }

    fn eval_unary(&self, op: &str, a_node: &AstExpr, prefer_vector: bool) -> Result<EvalValue, CgrmError> {
        let child_pref = prefer_vector && matches!(op, "neg" | "inv" | "rev");
        let a = self.eval_node(a_node, child_pref)?;
        match op {
            "neg" => match a {
                EvalValue::Scalar(x) => Ok(EvalValue::Scalar(-x)),
                EvalValue::Vector(v) => Ok(EvalValue::Vector(v.into_iter().map(|x| -x).collect())),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'neg' requires scalar or vector.", None)),
            },
            "abs" => match a {
                EvalValue::Scalar(x) => Ok(EvalValue::Scalar(x.abs())),
                EvalValue::Vector(v) => Ok(EvalValue::Scalar(vec_norm(&v))),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'abs' requires scalar or vector.", None)),
            },
            "not" => match a {
                EvalValue::Bool(b) => Ok(EvalValue::Bool(!b)),
                EvalValue::Scalar(x) if x.is_finite() => Ok(EvalValue::Bool(x == 0.0)),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'not' requires boolean or finite scalar.", None)),
            },
            "inv" => match a {
                EvalValue::Scalar(x) => {
                    if x == 0.0 {
                        return Err(CgrmError::new("ERR_DOMAIN", "Division by zero in 'inv(0)'.", Some("Operand must be non-zero.".into())));
                    }
                    Ok(EvalValue::Scalar(1.0 / x))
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
                EvalValue::Scalar(_) | EvalValue::Vector(_) => Ok(a),
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'rev' requires scalar, vector, or multivector.", None)),
            },
            _ => Err(CgrmError::new("ERR_INVALID_OP", format!("Unknown unary operator '{op}'."), None)),
        }
    }

    fn eval_binary(&self, op: &str, a_node: &AstExpr, b_node: &AstExpr, prefer_vector: bool) -> Result<EvalValue, CgrmError> {
        if matches!(op, "dot" | "wedge" | "geo") {
            let a = self.eval_node(a_node, true)?;
            let b = self.eval_node(b_node, true)?;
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
                return Ok(EvalValue::Scalar(d));
            }
            let wn = wedge_norm(&va, &vb);
            if !wn.is_finite() {
                return Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' bivector norm overflowed."), None));
            }
            if op == "wedge" {
                return Ok(EvalValue::Scalar(wn));
            }
            // Note: geo stores 0.5 * (u⊗v - v⊗u), so bivector_norm is 0.5 * wedge_norm
            return Ok(EvalValue::Multivector(Multivector {
                scalar: d,
                bivector_norm: 0.5 * wn,
                reversed: false,
            }));
        }

        let (a, b) = if matches!(op, "add" | "sub") {
            (self.eval_node(a_node, prefer_vector)?, self.eval_node(b_node, prefer_vector)?)
        } else if op == "mul" && prefer_vector {
            let a_pref = matches!(a_node, AstExpr::Var { name } if self.model.vec_slice(name).is_some())
                && !matches!(b_node, AstExpr::Var { .. });
            let a_val = self.eval_node(a_node, a_pref)?;
            let b_val = self.eval_node(b_node, !matches!(a_val, EvalValue::Vector(_)))?;
            (a_val, b_val)
        } else {
            (self.eval_node(a_node, false)?, self.eval_node(b_node, false)?)
        };

        if matches!(a, EvalValue::Multivector(_)) || matches!(b, EvalValue::Multivector(_)) {
            return Err(CgrmError::new(
                "ERR_DOMAIN",
                format!("Operator '{op}' does not accept a 'geo' multivector operand."),
                Some("Only 'rev' can wrap a 'geo' multivector.".into()),
            ));
        }

        match op {
            "add" | "sub" => match (a, b) {
                (EvalValue::Scalar(x), EvalValue::Scalar(y)) => rotor_add_sub(x, y, op == "sub")
                    .map(EvalValue::Scalar)
                    .map_err(|m| CgrmError::new("ERR_DOMAIN", m, None)),
                (EvalValue::Vector(va), EvalValue::Vector(vb)) => {
                    let out: Vec<f64> = if op == "add" {
                        va.iter().zip(&vb).map(|(x, y)| x + y).collect()
                    } else {
                        va.iter().zip(&vb).map(|(x, y)| x - y).collect()
                    };
                    Ok(EvalValue::Vector(out))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires matching scalar or vector operands."), None)),
            },
            "mul" => match (a, b) {
                (EvalValue::Scalar(x), EvalValue::Scalar(y)) => {
                    let res = x * y;
                    if !res.is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", "Multiplication overflowed float64.", None));
                    }
                    Ok(EvalValue::Scalar(res))
                }
                (EvalValue::Scalar(s), EvalValue::Vector(v)) | (EvalValue::Vector(v), EvalValue::Scalar(s)) => {
                    let out: Vec<f64> = v.into_iter().map(|x| x * s).collect();
                    if !out.iter().all(|x| x.is_finite()) {
                        return Err(CgrmError::new("ERR_DOMAIN", "Scalar-vector multiplication overflowed.", None));
                    }
                    Ok(EvalValue::Vector(out))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'mul' requires scalars or scalar × vector.", None)),
            },
            "div" => match (a, b) {
                (EvalValue::Scalar(x), EvalValue::Scalar(y)) => {
                    if y == 0.0 {
                        return Err(CgrmError::new("ERR_DOMAIN", "Division by zero.", Some("Ensure divisor is non-zero.".into())));
                    }
                    let res = x / y;
                    if !res.is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", "Division overflowed float64.", None));
                    }
                    Ok(EvalValue::Scalar(res))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'div' requires two scalars.", None)),
            },
            "pow" => match (a, b) {
                (EvalValue::Scalar(x), EvalValue::Scalar(y)) => {
                    let res = x.powf(y);
                    if !res.is_finite() {
                        return Err(CgrmError::new("ERR_DOMAIN", "Power operation produced complex or non-finite value.", None));
                    }
                    Ok(EvalValue::Scalar(res))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", "Operator 'pow' requires two scalars.", None)),
            },
            "and" | "or" => {
                let to_bool = |v: EvalValue| -> Result<bool, CgrmError> {
                    match v {
                        EvalValue::Bool(b) => Ok(b),
                        EvalValue::Scalar(x) if x.is_finite() => Ok(x != 0.0),
                        _ => Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires boolean or finite scalar."), None)),
                    }
                };
                let ba = to_bool(a)?;
                let bb = to_bool(b)?;
                Ok(EvalValue::Bool(if op == "and" { ba && bb } else { ba || bb }))
            }
            "eq" | "lt" | "gt" => match (a, b) {
                (EvalValue::Scalar(x), EvalValue::Scalar(y)) if x.is_finite() && y.is_finite() => {
                    let res = match op {
                        "eq" => (x - y).abs() <= (1e-9 * x.abs().max(y.abs())).max(1e-12),
                        "lt" => x < y,
                        _ => x > y,
                    };
                    Ok(EvalValue::Bool(res))
                }
                _ => Err(CgrmError::new("ERR_DOMAIN", format!("Operator '{op}' requires two finite scalars."), None)),
            },
            _ => Err(CgrmError::new("ERR_INVALID_OP", format!("Unknown binary operator '{op}'."), None)),
        }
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
