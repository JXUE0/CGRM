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

/// Tests run on 2 MiB threads, the default size of a thread in Rust. A stack overflow would abort the process,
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

#[test]
fn step_limit_stops_nested_integrals_and_long_loops() {
    let nested = |depth: usize| {
        (0..depth).fold("x0*x0".to_string(), |inner, k| format!("integrate({inner}, x{k}, 0, 1)"))
    };
    let many_names = (0..400).map(|k| format!("v{k}=1")).collect::<Vec<_>>().join(";");
    for (what, code, repeat) in [("five integrals", nested(5), 1), ("400 names, 1024 times", many_names, 1024)] {
        let mut eng = engine();
        eng.limit_steps(100_000);
        let started = std::time::Instant::now();
        let res = eng.execute_json(&json!({"op": "eval", "code": code, "repeat": repeat}).to_string());
        assert_eq!(res["code"], "ERR_LIMIT", "{what}: {res}");
        assert!(started.elapsed().as_secs() < 5, "{what}");
        assert_eq!(calc(&mut eng, "1 + 1")["code"], "ERR_LIMIT", "the limit covers every later command too");
    }
}

#[test]
fn ordinary_calculations_fit_the_step_limit_and_there_is_none_by_default() {
    let mut limited = engine();
    limited.limit_steps(100_000);
    let mut free = engine();
    for code in ["integrate(exp(-x**2), x, -5, 5)", "integrate(1/sqrt(x), x, 0, 1)", "solve(x**3 - 2, x, 1)"] {
        let (a, b) = (calc(&mut limited, code), calc(&mut free, code));
        assert_eq!(a["ok"], true, "{code}: {a}");
        assert_eq!(a["value"], b["value"], "{code}");
    }
}

#[test]
fn step_limit_counts_every_value_of_a_list_and_its_uncertainties() {
    let points: Vec<f64> = (1..=512).map(f64::from).collect();
    for code in ["x*x*x*x", "y = x*sum(x)", "fit_poly(w, x, 5)", "t_test(x, w)", "fit_curve(w, a*sin(b*w), a=1, b=2)"] {
        let mut eng = engine();
        eng.limit_steps(100_000);
        for cmd in [
            json!({"op": "assert", "s": "x", "r": "data", "o": points, "err": 0.5}),
            json!({"op": "assert", "s": "w", "r": "data", "o": points}),
        ] {
            assert_eq!(eng.execute_json(&cmd.to_string())["ok"], true);
        }
        let started = std::time::Instant::now();
        let res = eng.execute_json(&json!({"op": "eval", "code": code, "repeat": 1024}).to_string());
        assert_eq!(res["code"], "ERR_LIMIT", "{code}: {res}");
        assert!(started.elapsed().as_secs() < 5, "{code}");
    }
}
