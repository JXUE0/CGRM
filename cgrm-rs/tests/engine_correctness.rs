//! Regression tests for silent wrong answers in the evaluation engine.
//!
//! Every case here used to return `ok: true` with a wrong value. The same cases run against the
//! Python engine in `tests/test_engine_correctness.py`.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn run(eng: &mut CgrmEngine, cmd: Value) -> Value {
    eng.execute_json(&cmd.to_string())
}

/// Declare `name`; `extra` holds the optional `unit` and `err` fields.
fn declare(eng: &mut CgrmEngine, name: &str, value: f64, extra: Value) -> Value {
    let mut cmd = json!({"op": "assert", "s": name, "r": "value", "o": value});
    for (key, field) in extra.as_object().expect("extra fields are an object") {
        cmd[key.as_str()] = field.clone();
    }
    let res = run(eng, cmd);
    assert_eq!(res["ok"], true, "{res}");
    res
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    run(eng, json!({"op": "eval", "code": code}))
}

fn num(res: &Value, field: &str) -> f64 {
    res[field].as_f64().unwrap_or_else(|| panic!("no number '{field}' in {res}"))
}

/// `err_rss`, or zero for a result without uncertainty.
fn err(res: &Value) -> f64 {
    assert_eq!(res["ok"], true, "{res}");
    res["err_rss"].as_f64().unwrap_or(0.0)
}

fn assert_close(actual: f64, expected: f64, rel: f64) {
    let ok = (actual - expected).abs() <= rel * actual.abs().max(expected.abs());
    assert!(ok, "{actual} is not close to {expected}");
}

fn assert_error(res: &Value, code: &str, mentions: &str) {
    assert_eq!(res["ok"], false, "{res}");
    assert_eq!(res["code"], code, "{res}");
    let text = res["error"].as_str().unwrap_or_default();
    assert!(text.contains(mentions), "'{mentions}' is not in: {text}");
}

// --- 1. Numeric variable names are case-sensitive ---------------------------------------

#[test]
fn names_that_differ_only_in_case_are_different_variables() {
    let mut eng = engine();
    declare(&mut eng, "M", 5.972e24, json!({"unit": "kg"}));
    declare(&mut eng, "m", 70.0, json!({"unit": "kg"}));
    declare(&mut eng, "R", 6.371e6, json!({"unit": "m"}));
    let res = calc(&mut eng, "6.6743e-11 * M * m / R**2");
    assert_close(num(&res, "value"), 6.6743e-11 * 5.972e24 * 70.0 / 6.371e6_f64.powi(2), 1e-12);
}

#[test]
fn binding_a_name_keeps_the_other_case() {
    let mut eng = engine();
    declare(&mut eng, "T", 300.0, json!({"unit": "K"}));
    calc(&mut eng, "t = 5");
    let res = calc(&mut eng, "T");
    assert_eq!(num(&res, "value"), 300.0);
    assert_eq!(res["unit"], "K");
}

#[test]
fn wrong_case_is_an_error_that_suggests_the_declared_name() {
    let mut eng = engine();
    declare(&mut eng, "M", 10.0, json!({}));
    assert_error(&calc(&mut eng, "2 * m"), "ERR_DOMAIN", "'M'");
    let ast = run(&mut eng, json!({"op": "eval", "expr": {"t": "var", "name": "m"}}));
    assert_error(&ast, "ERR_UNKNOWN_ENTITY", "'M'");
    assert_error(&calc(&mut eng, "2 * K_B"), "ERR_DOMAIN", "'k_B'");
}

#[test]
fn scalar_named_like_a_concept_can_still_be_queried_with_its_facts() {
    let mut eng = engine();
    run(&mut eng, json!({"op": "assert", "s": "masa", "r": "IsA", "o": "magnitud"}));
    declare(&mut eng, "Masa", 3.0, json!({}));
    let res = run(&mut eng, json!({"op": "query", "s": "Masa", "r": "?", "o": "?", "top_k": 10}));
    let matches = res["matches"].as_array().expect("matches");
    assert!(matches.iter().any(|m| m["o"] == 3.0), "{res}");
    assert!(matches.iter().any(|m| m["o"] == "magnitud"), "{res}");
}

// --- 2. `i` is the loop counter only inside a loop --------------------------------------

#[test]
fn i_outside_a_loop_is_the_declared_variable() {
    let mut eng = engine();
    declare(&mut eng, "i", 2.0, json!({"unit": "A"}));
    declare(&mut eng, "R", 10.0, json!({"unit": "ohm"}));
    let res = calc(&mut eng, "i * R");
    assert_eq!(num(&res, "value"), 20.0);
    assert_eq!(res["unit"], "V");
}

#[test]
fn i_outside_a_loop_is_undefined_when_not_declared() {
    assert_error(&calc(&mut engine(), "i + 1"), "ERR_DOMAIN", "repeat");
}

#[test]
fn i_still_counts_iterations_inside_a_loop() {
    let mut eng = engine();
    declare(&mut eng, "total", 0.0, json!({}));
    let res = run(&mut eng, json!({"op": "eval", "code": "total = total + i", "repeat": 5}));
    assert_close(num(&res, "value"), 10.0, 1e-12);
}

// --- 3. Bound results keep their correlation with the measured variables ----------------

#[test]
fn assigned_copy_minus_its_source_has_no_uncertainty() {
    let mut eng = engine();
    declare(&mut eng, "L", 1.0, json!({"unit": "m", "err": 0.5}));
    let res = calc(&mut eng, "a = L; a - L");
    assert_eq!(num(&res, "value"), 0.0);
    assert_eq!(err(&res), 0.0);
}

#[test]
fn bind_field_keeps_correlation() {
    let mut eng = engine();
    declare(&mut eng, "L", 3.0, json!({"err": 0.5}));
    let var = json!({"t": "var", "name": "L"});
    run(&mut eng, json!({"op": "eval", "expr": {"t": "bin", "op": "mul", "a": var, "b": var}, "bind": "sq"}));
    let res = calc(&mut eng, "sq / L");
    assert_close(num(&res, "value"), 3.0, 1e-12);
    assert_close(err(&res), 0.5, 1e-12);
    assert_eq!(res["partials"], json!({"L": 1.0}));
}

#[test]
fn correlation_survives_several_steps() {
    let mut eng = engine();
    declare(&mut eng, "V", 12.0, json!({"err": 0.1}));
    declare(&mut eng, "R", 4.0, json!({"err": 0.05}));
    let steps = calc(&mut eng, "I_c = V / R; P = V * I_c; P");
    let direct = calc(&mut eng, "V**2 / R");
    assert_close(num(&steps, "value"), num(&direct, "value"), 1e-12);
    assert_close(err(&steps), err(&direct), 1e-12);
}

#[test]
fn new_measurement_does_not_change_results_bound_from_the_old_one() {
    let mut eng = engine();
    declare(&mut eng, "L", 10.0, json!({"err": 1.0}));
    calc(&mut eng, "a = 2 * L");
    declare(&mut eng, "L", 5.0, json!({"err": 0.1}));
    assert_close(err(&calc(&mut eng, "a")), 2.0, 1e-12);
    let res = calc(&mut eng, "a - 2 * L");
    assert_close(num(&res, "value"), 10.0, 1e-12);
    assert_close(err(&res), 2.0_f64.hypot(0.2), 1e-12);
}

#[test]
fn repeating_the_same_measurement_keeps_the_correlation() {
    let mut eng = engine();
    declare(&mut eng, "L", 10.0, json!({"err": 1.0}));
    calc(&mut eng, "a = 2 * L");
    declare(&mut eng, "L", 10.0, json!({"err": 1.0}));
    assert_eq!(err(&calc(&mut eng, "a - 2 * L")), 0.0);
}

#[test]
fn reassigning_a_variable_from_itself_keeps_its_uncertainty() {
    let mut eng = engine();
    declare(&mut eng, "L", 10.0, json!({"err": 1.0}));
    calc(&mut eng, "b = L; L = L * 2");
    assert_close(err(&calc(&mut eng, "L")), 2.0, 1e-12);
    assert_eq!(err(&calc(&mut eng, "L - 2 * b")), 0.0);
}

// --- 4. solve() converges relative to the scale of the problem --------------------------

#[test]
fn solve_with_small_numbers_finds_the_root() {
    let mut eng = engine();
    assert_close(num(&calc(&mut eng, "solve(1e-20*x - 5e-20, x, 1)"), "value"), 5.0, 1e-12);
    assert_close(num(&calc(&mut eng, "solve(x**2 - 1e-30, x, 1)"), "value"), 1e-15, 1e-12);
}

#[test]
fn solve_finds_an_expanded_double_root() {
    let res = calc(&mut engine(), "solve(x**2 - 2.2*x + 1.21, x, 3)");
    assert!((num(&res, "value") - 1.1).abs() < 1e-6, "{res}");
}

#[test]
fn solve_rejects_an_equation_without_a_root() {
    let mut eng = engine();
    assert_error(&calc(&mut eng, "solve(1e-20*x**2 + 1e-20, x, 1)"), "ERR_DOMAIN", "solve()");
    assert_error(&calc(&mut eng, "solve(exp(-x), x, 1)"), "ERR_DOMAIN", "solve()");
}

// --- 5. == has no absolute tolerance ----------------------------------------------------

#[test]
fn different_small_values_are_not_equal() {
    for code in ["m_e == m_p", "h_planck == 2*h_planck", "1e-15 == 3e-15", "1e-13 == 0"] {
        assert_eq!(calc(&mut engine(), code)["value"], false, "{code}");
    }
}

#[test]
fn values_equal_up_to_rounding_are_equal() {
    for code in ["0.1 + 0.2 == 0.3", "h_planck == h_planck", "0 == 0", "1e-30 == 1.0000000000001e-30"] {
        assert_eq!(calc(&mut engine(), code)["value"], true, "{code}");
    }
}

// --- 6. integrate() and solve() keep units and uncertainty ------------------------------

#[test]
fn integrate_keeps_unit_and_uncertainty() {
    let mut eng = engine();
    declare(&mut eng, "F", 5.0, json!({"unit": "N", "err": 0.1}));
    let res = calc(&mut eng, "integrate(F*x, x, 0, 1)");
    assert_close(num(&res, "value"), 2.5, 1e-12);
    assert_close(err(&res), 0.05, 1e-12);
    assert_eq!(res["unit"], "N");
}

#[test]
fn integrate_propagates_uncertain_bounds() {
    let mut eng = engine();
    declare(&mut eng, "b", 2.0, json!({"err": 0.1}));
    let res = calc(&mut eng, "integrate(x**2, x, 0, b)");
    assert_close(num(&res, "value"), 8.0 / 3.0, 1e-12);
    assert_close(err(&res), 0.4, 1e-12);
}

#[test]
fn solve_propagates_uncertainty() {
    let mut eng = engine();
    declare(&mut eng, "A", 4.0, json!({"err": 0.4}));
    let res = calc(&mut eng, "solve(x**2 - A, x, 1)");
    assert_close(num(&res, "value"), 2.0, 1e-12);
    assert_close(err(&res), 0.1, 1e-12);
    let partials = res["partials"].as_object().expect("partials");
    assert_eq!(partials.keys().collect::<Vec<_>>(), ["A"]);
}

#[test]
fn nested_solve_keeps_the_outer_derivative() {
    // y(x) = x**2 through an inner solve, then y(x) = 9
    let res = calc(&mut engine(), "solve(solve(y - x**2, y, 1) - 9, x, 1)");
    assert_close(num(&res, "value"), 3.0, 1e-12);
}

// --- 7. integrate() rejects integrals that do not converge ------------------------------

#[test]
fn divergent_integral_is_an_error() {
    for code in [
        "integrate(1/x**2, x, -1, 1)",
        "integrate(1/x, x, 0, 1)",
        "integrate(1/x, x, -1, 1)",
        "integrate(1/(x-0.3), x, 0, 1)",
    ] {
        assert_error(&calc(&mut engine(), code), "ERR_DOMAIN", "");
    }
}

#[test]
fn convergent_integral_is_accurate() {
    for (code, expected) in [
        ("integrate(1/sqrt(x), x, 0, 1)", 2.0),
        ("integrate(log(x), x, 0, 1)", -1.0),
        ("integrate(sin(200*x), x, 0, 1)", (1.0 - 200.0_f64.cos()) / 200.0),
        ("integrate(1e-30*x, x, 0, 1)", 5e-31),
        ("integrate(x**2, x, 1, 0)", -1.0 / 3.0),
    ] {
        assert_close(num(&calc(&mut engine(), code), "value"), expected, 1e-9);
    }
}

#[test]
fn integral_that_cancels_to_zero_converges() {
    let res = calc(&mut engine(), "integrate(sin(x), x, -1, 1)");
    assert!(num(&res, "value").abs() < 1e-15, "{res}");
}

// --- 8. Temperature differences ---------------------------------------------------------

#[test]
fn heating_water_with_a_temperature_difference() {
    let mut eng = engine();
    declare(&mut eng, "m", 1.0, json!({"unit": "kg"}));
    declare(&mut eng, "c", 4186.0, json!({"unit": "J/(kg*K)"}));
    assert_eq!(num(&declare(&mut eng, "dT", 10.0, json!({"unit": "delta_degC"})), "value"), 10.0);
    let res = calc(&mut eng, "m * c * dT");
    assert_close(num(&res, "value"), 41860.0, 1e-12);
    assert_eq!(res["unit"], "J");
}

#[test]
fn temperature_difference_can_be_negative_or_part_of_a_unit() {
    let mut eng = engine();
    for unit in ["delta_degC", "delta_K"] {
        let res = declare(&mut eng, "dT", -5.0, json!({"unit": unit}));
        assert_eq!(num(&res, "value"), -5.0);
        assert_eq!(res["unit"], "K");
    }
    assert_eq!(num(&declare(&mut eng, "k", 2.0, json!({"unit": "W/(m*delta_degC)"})), "value"), 2.0);
}

#[test]
fn absolute_temperature_below_zero_points_to_the_difference_unit() {
    let res = run(&mut engine(), json!({"op": "assert", "s": "dT", "r": "value", "o": -5.0, "unit": "K"}));
    assert_error(&res, "ERR_PHYSICAL_BOUND", "delta_K");
}

// --- 9. Addition and subtraction are plain IEEE-754 -------------------------------------

#[test]
fn integer_addition_is_exact() {
    let mut eng = engine();
    assert_eq!(num(&calc(&mut eng, "1 + 2"), "value"), 3.0);
    for a in (0..1000).step_by(37) {
        for b in (0..1000).step_by(41) {
            assert_eq!(num(&calc(&mut eng, &format!("{a} + {b}")), "value"), (a + b) as f64);
            assert_eq!(num(&calc(&mut eng, &format!("{a} - {b}")), "value"), (a - b) as f64);
        }
    }
}

#[test]
fn a_sum_can_feed_a_bitwise_operator() {
    assert_eq!(num(&calc(&mut engine(), "(1 + 2) ^ 1"), "value"), 2.0);
}
