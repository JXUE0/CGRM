//! Canonical 4-primitive contract, AST schema, and self-correcting validator for CGRM (Rust).

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use unicode_normalization::UnicodeNormalization;

use crate::science::MAX_UNIT_CHARS;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CgrmError {
    pub code: String,
    pub message: String,
    pub hint: Option<String>,
}

impl CgrmError {
    pub fn new(code: &str, message: impl Into<String>, hint: Option<String>) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
            hint,
        }
    }

    pub fn to_llm_str(&self) -> String {
        match &self.hint {
            Some(h) => format!("{}: {} | HINT: {}", self.code, self.message, h),
            None => format!("{}: {}", self.code, self.message),
        }
    }
}

/// Normalize to NFC, trim, and collapse internal whitespace.
pub fn normalize_identifier(raw: &str) -> String {
    let nfc: String = raw.nfc().collect();
    nfc.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strip diacritics while preserving Spanish ñ / Ñ.
pub fn strip_accents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == 'ñ' || ch == 'Ñ' {
            out.push(ch);
            continue;
        }
        let mut buf = [0u8; 4];
        let slice = ch.encode_utf8(&mut buf);
        for d in slice.nfd() {
            // Skip combining diacritical marks (Mn range 0x0300..=0x036F)
            let code = d as u32;
            if !(0x0300..=0x036F).contains(&code) {
                out.push(d);
            }
        }
    }
    out
}

/// Matches Python `_IDENT_PATTERN = r"^[^\W\d_][\w\s-]{0,63}$"`.
pub fn is_valid_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_alphabetic() {
        return false;
    }
    let count = 1 + chars.clone().count();
    if count > 64 {
        return false;
    }
    chars.all(|c| c.is_alphanumeric() || c == '_' || c == ' ' || c == '-')
}

pub fn is_valid_query_term(s: &str) -> bool {
    s == "?" || is_valid_identifier(s)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "t", deny_unknown_fields)]
pub enum AstExpr {
    #[serde(rename = "num")]
    Num { v: f64 },
    #[serde(rename = "var")]
    Var { name: String },
    #[serde(rename = "un")]
    Un { op: String, a: Box<AstExpr> },
    #[serde(rename = "bin")]
    Bin {
        op: String,
        a: Box<AstExpr>,
        b: Box<AstExpr>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum AssertObject {
    Scalar(f64),
    Entity(String),
    List(Vec<f64>),
}

/// Measurement uncertainty: one for every value, or one per value of a list.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Uncertainty {
    One(f64),
    Each(Vec<f64>),
}

/// Values in one list of data.
pub const MAX_LIST: usize = 512;

fn default_weight() -> f64 {
    1.0
}

fn default_top_k() -> usize {
    3
}

fn default_repeat() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum CgrmCommand {
    #[serde(rename = "assert")]
    Assert {
        s: String,
        r: String,
        o: AssertObject,
        #[serde(default = "default_weight")]
        w: f64,
        #[serde(default)]
        err: Option<Uncertainty>,
        #[serde(default)]
        unit: Option<String>,
    },
    #[serde(rename = "query")]
    Query {
        s: String,
        r: String,
        o: String,
        #[serde(default = "default_top_k")]
        top_k: usize,
    },
    #[serde(rename = "eval")]
    Eval {
        #[serde(default)]
        expr: Option<AstExpr>,
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        trace: bool,
        #[serde(default)]
        bind: Option<String>,
        #[serde(default = "default_repeat")]
        repeat: usize,
    },
    #[serde(rename = "state")]
    State { action: String },
}

pub const UNARY_OPS: &[&str] = &[
    "neg", "not", "abs", "inv", "rev", "sqrt", "sin", "cos", "tan", "exp", "log", "log10", "bit_not",
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "gamma", "erf", "erfc",
];
pub const BINARY_OPS: &[&str] = &[
    "add", "sub", "mul", "div", "pow",
    "geo", "wedge", "dot",
    "and", "or", "eq", "lt", "gt",
    "bit_xor", "bit_and", "bit_or", "rotr32", "add_mod32",
    "atan2", "min", "max",
];
pub const STATE_ACTIONS: &[&str] = &["list_entities", "clear", "stats", "verify"];

/// Names as the Python engine writes them: ['a', 'b'].
fn quoted(names: &[String]) -> String {
    format!("[{}]", names.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", "))
}

fn close_matches<'a, I>(token: &str, candidates: I, n: usize) -> Vec<String>
where
    I: IntoIterator<Item = &'a String>,
{
    let low = token.to_lowercase();
    let mut scored: Vec<(f64, String)> = candidates
        .into_iter()
        .filter_map(|c| {
            let sim = strsim::jaro_winkler(&low, &c.to_lowercase());
            if sim >= 0.72 {
                Some((sim, c.clone()))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(n).map(|(_, s)| s).collect()
}

/// Suggest declared names for an undefined variable, starting with one that differs only in case.
pub fn undefined_variable_hint<'a, I, J>(token: &str, scalar_names: I, other_names: J) -> String
where
    I: IntoIterator<Item = &'a String>,
    J: IntoIterator<Item = &'a String>,
{
    let mut numeric: Vec<String> = scalar_names.into_iter().cloned().collect();
    numeric.extend(crate::science::CODATA_NAMES.iter().map(|n| n.to_string()));
    numeric.sort();
    numeric.dedup();
    let low = token.to_lowercase();
    let same_letters: Vec<String> = numeric
        .iter()
        .filter(|n| n.to_lowercase() == low)
        .map(|n| format!("'{n}'"))
        .collect();
    if !same_letters.is_empty() {
        return format!(
            "Variable names are case-sensitive. Did you mean {}?",
            same_letters.join(" or ")
        );
    }
    if token == "i" {
        return "'i' is the loop counter only when 'repeat' > 1. Declare it with assert to use it as a variable.".into();
    }
    let others: Vec<&String> = other_names.into_iter().collect();
    let close = close_matches(token, numeric.iter().chain(others.iter().copied()), 3);
    if close.is_empty() {
        "Declare it first with assert.".into()
    } else {
        format!("Similar: {}", quoted(&close))
    }
}

fn validate_ast_syntax(node: &mut AstExpr, vars: &mut Vec<String>) -> Result<(), CgrmError> {
    match node {
        AstExpr::Num { v } => {
            if !v.is_finite() {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    "Numeric constant must be finite.",
                    Some("Provide a finite IEEE-754 float64 value.".into()),
                ));
            }
        }
        AstExpr::Var { name } => {
            *name = normalize_identifier(name);
            if !is_valid_identifier(name) {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Invalid variable identifier '{name}'."),
                    Some("Identifiers must start with a letter and have length 1..64.".into()),
                ));
            }
            vars.push(name.clone());
        }
        AstExpr::Un { op, a } => {
            if !UNARY_OPS.contains(&op.as_str()) {
                let hint = if BINARY_OPS.contains(&op.as_str()) {
                    format!(
                        "Operator '{op}' is binary; change \"t\": \"un\" to \"t\": \"bin\" with fields \"a\" and \"b\"."
                    )
                } else {
                    format!("Valid unary ops: {UNARY_OPS:?}.")
                };
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Invalid unary operator '{op}'."),
                    Some(hint),
                ));
            }
            validate_ast_syntax(a, vars)?;
        }
        AstExpr::Bin { op, a, b } => {
            if !BINARY_OPS.contains(&op.as_str()) {
                let hint = if UNARY_OPS.contains(&op.as_str()) {
                    format!(
                        "Operator '{op}' is unary; change \"t\": \"bin\" to \"t\": \"un\" with field \"a\"."
                    )
                } else {
                    format!("Valid binary ops: {BINARY_OPS:?}.")
                };
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Invalid binary operator '{op}'."),
                    Some(hint),
                ));
            }
            validate_ast_syntax(a, vars)?;
            validate_ast_syntax(b, vars)?;
        }
    }
    Ok(())
}

fn precheck_ast_op_mismatch(val: &serde_json::Value) -> Result<(), CgrmError> {
    let Some(obj) = val.as_object() else {
        return Ok(());
    };
    let t = obj.get("t").and_then(|v| v.as_str());
    let op = obj.get("op").and_then(|v| v.as_str());
    if let (Some(t_str), Some(op_str)) = (t, op) {
        if t_str == "un" && BINARY_OPS.contains(&op_str) {
            return Err(CgrmError::new(
                "ERR_SYNTAX",
                format!("Invalid unary operator '{op_str}'."),
                Some(format!(
                    "Operator '{op_str}' is binary; change \"t\": \"un\" to \"t\": \"bin\" with fields \"a\" and \"b\"."
                )),
            ));
        }
        if t_str == "bin" && UNARY_OPS.contains(&op_str) {
            return Err(CgrmError::new(
                "ERR_SYNTAX",
                format!("Invalid binary operator '{op_str}'."),
                Some(format!(
                    "Operator '{op_str}' is unary; change \"t\": \"bin\" to \"t\": \"un\" with field \"a\"."
                )),
            ));
        }
    }
    if let Some(a) = obj.get("a") {
        precheck_ast_op_mismatch(a)?;
    }
    if let Some(b) = obj.get("b") {
        precheck_ast_op_mismatch(b)?;
    }
    Ok(())
}

/// Parse and semantically validate a raw JSON command against active memory.
pub fn validate_command<F>(
    raw_json: &str,
    known_entities: &HashSet<String>,
    known_relations: &HashSet<String>,
    scalar_vars: &HashSet<String>,
    resolver: F,
) -> Result<CgrmCommand, CgrmError>
where
    F: Fn(&str) -> Option<String>,
{
    // Pre-check JSON value to reject booleans in numeric/object positions cleanly
    let raw_val: serde_json::Value = serde_json::from_str(raw_json).map_err(|e| {
        CgrmError::new(
            "ERR_SYNTAX",
            format!("Invalid JSON: {e}"),
            Some("Use one of the 4 commands: assert, query, eval, or state.".into()),
        )
    })?;

    if let Some(obj) = raw_val.as_object() {
        if let Some(expr) = obj.get("expr") {
            precheck_ast_op_mismatch(expr)?;
        }
        if let Some(o_val) = obj.get("o") {
            if o_val.is_boolean() {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    "Field 'o' must be an entity identifier or finite number, not boolean.",
                    None,
                ));
            }
        }
        if let Some(tk) = obj.get("top_k") {
            if tk.is_boolean() {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    "Field 'top_k' must be an integer 1..10, not boolean.",
                    None,
                ));
            }
        }
    }

    let mut cmd: CgrmCommand = serde_json::from_value(raw_val).map_err(|e| {
        CgrmError::new(
            "ERR_SYNTAX",
            format!("Schema validation failed: {e}"),
            Some("Use one of the 4 commands: assert, query, eval, or state.".into()),
        )
    })?;

    let entity_exists = |token: &str| -> bool {
        let low = token.to_lowercase();
        crate::science::lookup_codata(token).is_some()
            || known_entities.contains(token)
            || known_entities.contains(&low)
            || scalar_vars.contains(token)
            || resolver(token).is_some()
    };

    match &mut cmd {
        CgrmCommand::Assert { s, r, o, w, err, unit } => {
            *s = normalize_identifier(s);
            *r = normalize_identifier(r);
            if !is_valid_identifier(s) || !is_valid_identifier(r) {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Invalid identifier in assert: s='{s}', r='{r}'."),
                    Some("Identifiers must start with a letter and have length 1..64.".into()),
                ));
            }
            if !w.is_finite() || *w < 0.0 || *w > 1.0 {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Weight 'w' must be in [0.0, 1.0], got {w}."),
                    None,
                ));
            }
            if unit.as_ref().is_some_and(|u| u.chars().count() > MAX_UNIT_CHARS) {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Field 'unit' has at most {MAX_UNIT_CHARS} characters."),
                    None,
                ));
            }
            let errs = match err {
                Some(Uncertainty::One(ev)) => std::slice::from_ref(ev),
                Some(Uncertainty::Each(list)) => list.as_slice(),
                None => &[],
            };
            if let Some(ev) = errs.iter().find(|ev| !ev.is_finite() || **ev < 0.0) {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Uncertainty 'err' must be finite and >= 0, got {ev}."),
                    None,
                ));
            }
            if let Some(Uncertainty::Each(list)) = err {
                let expected = if let AssertObject::List(values) = o { values.len() } else { 1 };
                if !matches!(o, AssertObject::List(_)) || list.len() != expected {
                    return Err(CgrmError::new(
                        "ERR_DOMAIN",
                        format!("'err' has {} values and 'o' has {expected}.", list.len()),
                        Some("Give one err for all the values, or a list with one err per value.".into()),
                    ));
                }
            }
            match o {
                AssertObject::Scalar(v) => {
                    if !v.is_finite() {
                        return Err(CgrmError::new(
                            "ERR_SYNTAX",
                            "Scalar 'o' must be finite.",
                            None,
                        ));
                    }
                }
                AssertObject::List(values) => {
                    if values.is_empty() || values.len() > MAX_LIST {
                        return Err(CgrmError::new(
                            "ERR_SYNTAX",
                            format!("A list needs 1 to {MAX_LIST} values, got {}.", values.len()),
                            None,
                        ));
                    }
                    if !values.iter().all(|v| v.is_finite()) {
                        return Err(CgrmError::new("ERR_SYNTAX", "The values of a list must be finite.", None));
                    }
                }
                AssertObject::Entity(ent) => {
                    if err.is_some() || unit.is_some() {
                        return Err(CgrmError::new(
                            "ERR_DOMAIN",
                            "Fields 'err' and 'unit' are only valid for numeric scalar assertions.",
                            Some("Pass a numeric 'o' value when specifying 'err' or 'unit'.".into()),
                        ));
                    }
                    *ent = normalize_identifier(ent);
                    if !is_valid_identifier(ent) {
                        return Err(CgrmError::new(
                            "ERR_SYNTAX",
                            format!("Invalid entity identifier 'o'='{ent}'."),
                            None,
                        ));
                    }
                }
            }
        }
        CgrmCommand::Query { s, r, o, top_k } => {
            *s = normalize_identifier(s);
            *r = normalize_identifier(r);
            *o = normalize_identifier(o);
            if !is_valid_query_term(s) || !is_valid_query_term(r) || !is_valid_query_term(o) {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    "Query terms must be '?' or valid identifiers.",
                    None,
                ));
            }
            if *top_k < 1 || *top_k > 10 {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("'top_k' must be in 1..10, got {top_k}."),
                    None,
                ));
            }
            let wildcards = [s.as_str(), r.as_str(), o.as_str()]
                .iter()
                .filter(|&&t| t == "?")
                .count();
            if wildcards == 0 {
                return Err(CgrmError::new(
                    "ERR_DOMAIN",
                    "Query requires at least one '?' wildcard.",
                    Some("Replace s, r, or o with '?' to search for the unknown term.".into()),
                ));
            }
            if wildcards == 3 {
                return Err(CgrmError::new(
                    "ERR_DOMAIN",
                    "Query cannot have all three terms as '?'.",
                    Some("Provide at least one entity or relation, or call state(list_entities).".into()),
                ));
            }
            for term in [s.as_str(), o.as_str()] {
                if term != "?" && !entity_exists(term) {
                    let close = close_matches(
                        term,
                        known_entities.iter().chain(scalar_vars.iter()),
                        3,
                    );
                    let hint = if close.is_empty() {
                        "Run state(list_entities) or declare it with assert.".into()
                    } else {
                        format!("Similar in memory: {}", quoted(&close))
                    };
                    return Err(CgrmError::new(
                        "ERR_UNKNOWN_ENTITY",
                        format!("Unknown entity '{term}'."),
                        Some(hint),
                    ));
                }
            }
            if r != "?" {
                let r_low = r.to_lowercase();
                let found = known_relations.contains(r.as_str())
                    || known_relations.iter().any(|k| k.to_lowercase() == r_low);
                if !found {
                    let close = close_matches(r, known_relations.iter(), 3);
                    let hint = if close.is_empty() {
                        "Use '?' as relation wildcard.".into()
                    } else {
                        format!("Known relations: {close:?}")
                    };
                    return Err(CgrmError::new(
                        "ERR_UNKNOWN_ENTITY",
                        format!("Unknown relation '{r}'."),
                        Some(hint),
                    ));
                }
            }
        }
        CgrmCommand::Eval {
            expr,
            code,
            trace: _,
            bind,
            repeat,
        } => {
            if expr.is_some() == code.is_some() {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    "Command 'eval' requires exactly one of 'expr' (JSON AST) or 'code' (compact DSL string).",
                    Some("Provide either {\"op\":\"eval\",\"expr\":...} or {\"op\":\"eval\",\"code\":\"...\"}.".into()),
                ));
            }
            if *repeat < 1 || *repeat > 1024 {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Field 'repeat' must be in 1..1024, got {repeat}."),
                    None,
                ));
            }
            if let Some(b) = bind {
                *b = normalize_identifier(b);
                if !is_valid_identifier(b) {
                    return Err(CgrmError::new(
                        "ERR_SYNTAX",
                        format!("Invalid bind identifier '{b}'."),
                        None,
                    ));
                }
            }
            if let Some(ast_expr) = expr {
                let mut vars = Vec::new();
                validate_ast_syntax(ast_expr, &mut vars)?;
                for v in vars {
                    if !entity_exists(&v) {
                        let hint = undefined_variable_hint(&v, scalar_vars, known_entities);
                        return Err(CgrmError::new(
                            "ERR_UNKNOWN_ENTITY",
                            format!("Undefined variable '{v}'."),
                            Some(hint),
                        ));
                    }
                }
            }
        }
        CgrmCommand::State { action } => {
            if !STATE_ACTIONS.contains(&action.as_str()) {
                return Err(CgrmError::new(
                    "ERR_SYNTAX",
                    format!("Unknown state action '{action}'."),
                    Some(format!("Valid actions: {STATE_ACTIONS:?}.")),
                ));
            }
        }
    }

    Ok(cmd)
}
