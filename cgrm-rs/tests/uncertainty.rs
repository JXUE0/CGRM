//! The err of results that bend within the err of their inputs, where the first derivatives are not enough.
//!
//! `tests/uncertainty_cases.json` holds the cases; the Python package runs the same file in
//! `tests/test_uncertainty.py`. Expected values come from the source each case names, not from CGRM.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

const CASES: &str = include_str!("../../tests/uncertainty_cases.json");

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn run(eng: &mut CgrmEngine, cmd: &Value) -> Value {
    eng.execute_json(&cmd.to_string())
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    run(eng, &json!({"op": "eval", "code": code}))
}

fn declare(eng: &mut CgrmEngine, name: &str, value: Value, err: f64) {
    let res = run(eng, &json!({"op": "assert", "s": name, "r": "value", "o": value, "err": err}));
    assert_eq!(res["ok"], true, "{res}");
}

fn close(got: &Value, want: f64, rel: f64) -> bool {
    got.as_f64().is_some_and(|v| (v - want).abs() <= (rel * want.abs()).max(1e-15))
}

/// What differs from the case, if anything.
fn check(case: &Value) -> Option<String> {
    let mut eng = engine();
    for cmd in case["setup"].as_array().unwrap() {
        assert_eq!(run(&mut eng, cmd)["ok"], true);
    }
    let res = calc(&mut eng, case["code"].as_str().unwrap());
    let mut right = true;
    if let Some(code) = case.get("error") {
        right &= res["code"] == *code;
        right &= res["error"].as_str().unwrap_or_default().contains(case["contains"].as_str().unwrap());
    } else {
        right &= res["ok"] == true;
    }
    if let Some(err) = case.get("err_rss").and_then(|e| e.as_f64()) {
        right &= close(&res["err_rss"], err, case["rel"].as_f64().unwrap());
        right &= res.get("nonlinear").is_none() == case.get("exact").is_some();
        if let Some(mean) = case.get("mean").and_then(|m| m.as_f64()) {
            let (got, interval) = (&res["nonlinear"]["mean"], &res["nonlinear"]["interval_95"]);
            right &= got.as_f64().is_some_and(|got| (got - mean).abs() <= 0.02 * err);
            right &= interval[0].as_f64() < Some(mean) && Some(mean) < interval[1].as_f64();
        }
    }
    for text in case.get("notes").and_then(|n| n.as_array()).into_iter().flatten() {
        right &= res["notes"].to_string().contains(text.as_str().unwrap());
    }
    (!right).then(|| format!("{}: {res}", case["name"]))
}

#[test]
fn shared_cases() {
    let cases: Value = serde_json::from_str(CASES).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(cases.len() >= 20);
    let failures: Vec<String> = cases.iter().filter_map(check).collect();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// The same formula in one step or in several, or through a variable bound by an earlier command.
#[test]
fn a_stored_result_keeps_how_it_bends() {
    let mut eng = engine();
    declare(&mut eng, "x", json!(0.2), 0.5);
    let whole = calc(&mut eng, "exp(x**2) - x");
    let steps = calc(&mut eng, "y = x**2; exp(y) - x");
    let square = run(&mut eng, &json!({"op": "eval", "code": "x**2", "bind": "z"}));
    let later = calc(&mut eng, "exp(z) - x");
    assert!(whole["err_rss"].is_number());
    assert_eq!(whole["err_rss"], steps["err_rss"]);
    assert_eq!(whole["err_rss"], later["err_rss"]);
    assert_eq!(steps["bound_vars"]["y"]["nonlinear"], square["nonlinear"]);
}

#[test]
fn a_new_declaration_does_not_change_what_was_computed_before() {
    let mut eng = engine();
    declare(&mut eng, "x", json!(0.0), 0.5);
    let before = calc(&mut eng, "y = x**2")["err_rss"].as_f64().unwrap();
    declare(&mut eng, "x", json!(3.0), 0.1);
    assert_eq!(calc(&mut eng, "y")["err_rss"], before);
    assert!(close(&calc(&mut eng, "y + x")["err_rss"], before.hypot(0.1), 0.01));
}

#[test]
fn the_budget_tells_what_each_input_adds() {
    let mut eng = engine();
    declare(&mut eng, "a", json!(0.0), 0.5);
    declare(&mut eng, "b", json!(1.0), 0.1);
    let res = calc(&mut eng, "a**2 + b");
    assert!(close(&res["error_budget"]["a"], 2f64.sqrt() / 4.0, 0.01), "{res}");
    assert!(close(&res["error_budget"]["b"], 0.1, 0.01), "{res}");
    assert!(close(&res["err_max"], 0.35, 1e-9), "{res}");
}

#[test]
fn every_value_of_a_list_has_its_own_err() {
    let mut eng = engine();
    let values = [0.0f64, 1.0, 100.0];
    declare(&mut eng, "d", json!(values), 0.5);
    let res = calc(&mut eng, "d**2");
    for (i, v) in values.iter().enumerate() {
        assert!(close(&res["err_rss"][i], (4.0 * v * v * 0.25 + 2.0 * 0.0625).sqrt(), 0.01), "{res}");
    }
    assert!(calc(&mut eng, "sqrt(d + 0.001)")["error"].to_string().contains("value 0 of the list"));
}

/// Without steps left for it, the err stays first-order and a note says so; the calculation goes on.
#[test]
fn a_formula_too_long_to_repeat_says_so() {
    let mut eng = engine();
    declare(&mut eng, "x", json!(1.0), 0.4);
    eng.limit_steps(100);
    let res = calc(&mut eng, "x**2");
    assert!(close(&res["err_rss"], 0.8, 1e-12), "{res}");
    assert!(res["notes"].to_string().contains("too long"), "{res}");
    assert_eq!(calc(&mut eng, "x + 1")["ok"], true);
}

#[test]
fn a_fit_weighs_with_the_err_of_a_formula_that_bends() {
    let mut eng = engine();
    declare(&mut eng, "t", json!([1, 2, 3, 4]), 0.0);
    declare(&mut eng, "N", json!([100, 60, 37, 22]), 4.0);
    let errs = calc(&mut eng, "log(N)")["err_rss"].clone();
    let logs: Vec<f64> = [100.0f64, 60.0, 37.0, 22.0].iter().map(|n| n.ln()).collect();
    let y = json!({"op": "assert", "s": "y", "r": "value", "o": logs, "err": errs});
    assert_eq!(eng.execute_json(&y.to_string())["ok"], true);
    let (bent, plain) = (calc(&mut eng, "fit_line(t, log(N))"), calc(&mut eng, "fit_line(t, y)"));
    for name in ["slope", "intercept"] {
        assert!(close(&bent[name]["value"], plain[name]["value"].as_f64().unwrap(), 1e-12), "{bent} {plain}");
        assert!(close(&bent[name]["err_rss"], plain[name]["err_rss"].as_f64().unwrap(), 0.01), "{bent} {plain}");
    }
}

#[test]
fn a_result_without_measured_inputs_has_a_plain_zero_err() {
    let mut eng = engine();
    declare(&mut eng, "L", json!(3), 0.1);
    let res = calc(&mut eng, "a = L; a - L");
    assert_eq!(res["err_rss"].to_string(), "0.0", "{res}");
}

#[test]
fn no_uncertainty_is_zero_and_not_negative_zero() {
    let mut eng = engine();
    declare(&mut eng, "L", json!(1.0), 0.5);
    let res = calc(&mut eng, "a = L; a - L");
    assert_eq!(res["err_rss"].to_string(), "0.0", "{res}");
}
