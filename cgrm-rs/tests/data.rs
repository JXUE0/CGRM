//! Lists of data: arithmetic, statistics, fits and tests, and other faults that both engines had.
//!
//! `tests/data_cases.json`, `tests/engine_cases.json` and `tests/laws_cases.json` hold the cases; the Python package runs
//! the same files in `tests/test_data.py`.
//! Expected values come from the source each case names, not from CGRM.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

const CASES: &str = include_str!("../../tests/data_cases.json");
const ENGINE_CASES: &str = include_str!("../../tests/engine_cases.json");
const LAWS_CASES: &str = include_str!("../../tests/laws_cases.json");
const ATOMIC_WEIGHTS: &str = include_str!("../../tests/atomic_weights.json");

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn run(eng: &mut CgrmEngine, cmd: Value) -> Value {
    eng.execute_json(&cmd.to_string())
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    run(eng, json!({"op": "eval", "code": code}))
}

fn find<'a>(res: &'a Value, path: &str) -> Option<&'a Value> {
    res.pointer(&format!("/{}", path.replace('.', "/")))
}

/// What differs from the case, if anything.
fn check(case: &Value) -> Result<(), String> {
    let mut eng = engine();
    for cmd in case["setup"].as_array().unwrap() {
        let res = run(&mut eng, cmd.clone());
        if res["ok"] != true {
            return Err(res.to_string());
        }
    }
    let res = match case.get("command") {
        Some(command) => run(&mut eng, command.clone()),
        None => calc(&mut eng, case["code"].as_str().unwrap()),
    };
    if let Some(code) = case.get("error") {
        let text = res["error"].as_str().unwrap_or_default();
        let contains = case.get("contains").and_then(|c| c.as_str()).unwrap_or_default();
        return if res["code"] == *code && text.contains(contains) { Ok(()) } else { Err(res.to_string()) };
    }
    if res["ok"] != true {
        return Err(res.to_string());
    }
    let rel = case["rel"].as_f64().unwrap();
    for (path, want) in case["expect"].as_object().unwrap() {
        let got = find(&res, path);
        let same = match (got.and_then(|v| v.as_f64()), want.as_f64()) {
            (Some(g), Some(w)) => (g - w).abs() <= rel * w.abs(),
            _ => got == Some(want),
        };
        if !same {
            return Err(format!("{path}: {got:?}, expected {want}"));
        }
    }
    for (path, limit) in case.get("max").and_then(|m| m.as_object()).into_iter().flatten() {
        let got = find(&res, path).and_then(|v| v.as_f64());
        if !got.is_some_and(|g| g.abs() <= limit.as_f64().unwrap()) {
            return Err(format!("{path}: {got:?}, expected at most {limit}"));
        }
    }
    for path in case.get("absent").and_then(|a| a.as_array()).into_iter().flatten() {
        if let Some(got) = find(&res, path.as_str().unwrap()) {
            return Err(format!("{path}: {got}, expected nothing"));
        }
    }
    for text in case.get("notes").and_then(|n| n.as_array()).into_iter().flatten() {
        if !res["notes"].to_string().contains(text.as_str().unwrap()) {
            return Err(format!("no note with {text}: {res}"));
        }
    }
    Ok(())
}

#[test]
fn shared_cases() {
    let read = |text: &str| -> Value { serde_json::from_str(text).unwrap() };
    let files = [read(CASES), read(ENGINE_CASES), read(LAWS_CASES)];
    let cases: Vec<&Value> = files.iter().flat_map(|file| file.as_array().unwrap()).collect();
    assert!(cases.len() >= 175);
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|case| check(case).err().map(|why| format!("{}: {why}", case["name"])))
        .collect();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn declaring_a_list_reports_what_was_stored() {
    let mut eng = engine();
    let cmd = json!({"op": "assert", "s": "d", "r": "length", "o": [1, 2.5, 4], "err": 0.1, "unit": "cm"});
    let res = run(&mut eng, cmd);
    assert_eq!(res["ok"], true, "{res}");
    assert_eq!((&res["kind"], &res["n"], &res["unit"]), (&json!("list"), &json!(3), &json!("m")));
    assert_eq!((&res["min"], &res["max"], &res["err"]), (&json!(0.01), &json!(0.04), &json!(0.001)));
    let listed = run(&mut eng, json!({"op": "state", "action": "list_entities"}));
    assert_eq!(listed["lists"], json!({"d": {"r": "length", "n": 3}}));
    let found = run(&mut eng, json!({"op": "query", "s": "d", "r": "?", "o": "?"}));
    assert_eq!(found["matches"][0]["o"], "list of 3 values", "{found}");
    assert_eq!(run(&mut eng, json!({"op": "state", "action": "clear"}))["ok"], true);
    assert_eq!(calc(&mut eng, "mean(d)")["code"], "ERR_DOMAIN");
}

#[test]
fn bad_lists_are_rejected() {
    let long = vec![1.0; 513];
    for (o, extra, code) in [
        (json!([]), json!({}), "ERR_SYNTAX"),
        (json!(long), json!({}), "ERR_SYNTAX"),
        (json!([1, "a"]), json!({}), "ERR_SYNTAX"),
        (json!([1, true]), json!({}), "ERR_SYNTAX"),
        (json!([1, [2]]), json!({}), "ERR_SYNTAX"),
        (json!([1, 2]), json!({"err": -0.1}), "ERR_SYNTAX"),
        (json!([1, 2]), json!({"err": [0.1, -0.1]}), "ERR_SYNTAX"),
        (json!([1, 2]), json!({"err": [0.1]}), "ERR_DOMAIN"),
        (json!(1), json!({"err": [0.1]}), "ERR_DOMAIN"),
        (json!([1, 2]), json!({"unit": "parsnip"}), "ERR_DIMENSION_MISMATCH"),
        (json!([1, -2]), json!({"unit": "K"}), "ERR_PHYSICAL_BOUND"),
    ] {
        let mut cmd = json!({"op": "assert", "s": "d", "r": "data", "o": o});
        for (key, value) in extra.as_object().unwrap() {
            cmd[key] = value.clone();
        }
        let res = run(&mut engine(), cmd);
        assert_eq!(res["code"], code, "{res}");
    }
}

#[test]
fn a_list_can_have_512_values() {
    let mut eng = engine();
    let values: Vec<f64> = (0..512).map(f64::from).collect();
    assert_eq!(run(&mut eng, json!({"op": "assert", "s": "d", "r": "data", "o": values, "err": 0.5}))["ok"], true);
    assert_eq!(calc(&mut eng, "mean(d)")["value"], 255.5);
}

#[test]
fn the_loop_counter_reads_a_list() {
    let mut eng = engine();
    run(&mut eng, json!({"op": "assert", "s": "x", "r": "data", "o": [1, 2, 4]}));
    run(&mut eng, json!({"op": "assert", "s": "acc", "r": "value", "o": 0}));
    let res = run(&mut eng, json!({"op": "eval", "code": "acc = acc + x[i] * x[i]", "repeat": 3}));
    assert_eq!(res["value"], 21.0, "{res}");
}

#[test]
fn a_list_works_in_the_json_expression_format() {
    let mut eng = engine();
    run(&mut eng, json!({"op": "assert", "s": "x", "r": "data", "o": [1, 2, 4]}));
    let double = json!({"t": "bin", "op": "mul", "a": {"t": "num", "v": 2}, "b": {"t": "var", "name": "x"}});
    let res = run(&mut eng, json!({"op": "eval", "expr": double, "bind": "y"}));
    assert_eq!((&res["kind"], &res["bound"]), (&json!("list"), &json!("y")), "{res}");
    assert_eq!(res["value"], json!([2.0, 4.0, 8.0]));
    assert_eq!(calc(&mut eng, "sum(y)")["value"], 14.0);
}

/// Values of the Commission on Isotopic Abundances and Atomic Weights (ciaaw.org), read in December 2026.
#[test]
fn standard_atomic_weights() {
    let weights: Value = serde_json::from_str(ATOMIC_WEIGHTS).unwrap();
    let mut eng = engine();
    for (symbol, weight) in weights.as_object().unwrap() {
        let got = calc(&mut eng, &format!("molar_mass({symbol})"))["value"].as_f64().unwrap();
        let want = weight.as_f64().unwrap() * 1e-3;
        assert!((got - want).abs() <= 1e-15 * want, "{symbol}: {got}, expected {want}");
    }
}
