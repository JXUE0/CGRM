//! Expressions too complex to evaluate return an error instead of overflowing the stack.
//!
//! The Python engine has the same cases in `tests/test_compact_dsl.py`.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    eng.execute_json(&json!({"op": "eval", "code": code}).to_string())
}

/// Tests run on 2 MiB threads, the same size as the proxy's. A stack overflow would abort the process,
/// so each case below is only safe to run with the limits in place.
#[test]
fn too_complex_expression_is_an_error_and_not_a_crash() {
    let mut eng = engine();
    for (what, code) in [
        ("parentheses", format!("{}1{}", "(".repeat(1000), ")".repeat(1000))),
        ("calls", format!("{}1{}", "sqrt(".repeat(600), ")".repeat(600))),
        ("signs", format!("{}1", "-".repeat(4000))),
        ("powers", vec!["1"; 1000].join("**")),
        ("indexes", format!("{}0{}", "k[".repeat(1000), "]".repeat(1000))),
        ("long sum", vec!["1"; 2000].join("+")),
    ] {
        let res = calc(&mut eng, &code);
        assert_eq!(res["ok"], false, "{what}");
        assert_eq!(res["code"], "ERR_SYNTAX", "{what}: {res}");
        assert!(res["error"].as_str().unwrap().contains("limit"), "{what}: {res}");
    }
    assert_eq!(calc(&mut eng, "1 + 1")["value"], 2.0);
}

#[test]
fn expression_inside_the_limits_still_works() {
    let mut eng = engine();
    for (code, expected) in [
        (format!("{}1{}", "(".repeat(60), ")".repeat(60)), 1.0),
        (format!("{}1{}", "sqrt(".repeat(60), ")".repeat(60)), 1.0),
        (vec!["1"; 250].join("+"), 250.0),
        (vec!["1 + 1"; 500].join("; "), 2.0),
    ] {
        assert_eq!(calc(&mut eng, &code)["value"], expected, "{code}");
    }
}

#[test]
fn deeply_nested_json_does_not_crash() {
    let mut eng = engine();
    for depth in [60, 120, 2000] {
        let code = format!("{}{}{}", r#"{"t":"un","op":"neg","a":"#.repeat(depth), r#"{"t":"num","v":1}"#, "}".repeat(depth));
        let res = eng.execute_json(&format!(r#"{{"op":"eval","expr":{code}}}"#));
        assert_eq!(res["ok"], depth == 60 || depth == 120, "depth {depth}: {res}");
    }
}
