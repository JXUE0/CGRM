//! Inverse trigonometric, hyperbolic, gamma and error functions.
//!
//! The Python package has the same cases in `tests/test_functions.py`.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

/// Function, argument, value and derivative, computed with mpmath at 50 digits.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const REFERENCE: &[(&str, f64, f64, Option<f64>)] = &[
    ("asin", 1e-09, 1e-09, Some(1.0)),
    ("asin", 0.5, 0.5235987755982989, Some(1.1547005383792515)),
    ("asin", 0.9999999, 1.5703491131957876, Some(2236.068033989975)),
    ("asin", -1.0, -1.5707963267948966, None),
    ("acos", 1e-09, 1.5707963257948967, Some(-1.0)),
    ("acos", 0.5, 1.0471975511965979, Some(-1.1547005383792515)),
    ("acos", 0.9999999, 0.00044721359910904126, Some(-2236.068033989975)),
    ("acos", -1.0, 3.141592653589793, None),
    ("atan", 1e-09, 1e-09, Some(1.0)),
    ("atan", 1.0, 0.7853981633974483, Some(0.5)),
    ("atan", 10000000000.0, 1.5707963266948965, None),
    ("atan", -3.0, -1.2490457723982544, Some(0.1)),
    ("sinh", 1e-09, 1e-09, Some(1.0)),
    ("sinh", 1.0, 1.1752011936438014, Some(1.5430806348152437)),
    ("sinh", -20.0, -242582597.70489514, Some(242582597.70489514)),
    ("sinh", 700.0, 5.0711602736750225e+303, None),
    ("cosh", 1e-09, 1.0, Some(1e-09)),
    ("cosh", 1.0, 1.5430806348152437, Some(1.1752011936438014)),
    ("cosh", -20.0, 242582597.70489514, Some(-242582597.70489514)),
    ("cosh", 700.0, 5.0711602736750225e+303, None),
    ("tanh", 1e-09, 1e-09, Some(1.0)),
    ("tanh", 0.5, 0.46211715726000974, Some(0.7864477329659274)),
    ("tanh", -3.0, -0.9950547536867305, Some(0.00986603716544019)),
    ("tanh", 30.0, 1.0, Some(3.502604305078608e-26)),
    ("asinh", 1e-09, 1e-09, Some(1.0)),
    ("asinh", 1.0, 0.881373587019543, Some(0.7071067811865476)),
    ("asinh", -10000000000.0, -23.7189981105004, None),
    ("asinh", 1e+300, 691.4686750787737, None),
    ("acosh", 1.0, 0.0, None),
    ("acosh", 1.0000001, 0.0004472135919037347, Some(2236.067920945309)),
    ("acosh", 2.0, 1.3169578969248168, Some(0.5773502691896257)),
    ("acosh", 1e+300, 691.4686750787737, None),
    ("atanh", 1e-09, 1e-09, Some(1.0)),
    ("atanh", 0.5, 0.5493061443340549, Some(1.3333333333333333)),
    ("atanh", -0.9999999, -8.40562139102231, Some(5000000.252631792)),
    ("gamma", 1e-09, 999999999.4227843, Some(-9.999999999999999e+17)),
    ("gamma", 0.5, 1.772453850905516, Some(-3.480230906913262)),
    ("gamma", 1.0000001, 0.9999999422784434, Some(-0.5772154670903609)),
    ("gamma", 5.0, 24.0, Some(36.146824042363214)),
    ("gamma", 23.5, 5.361303587544414e+21, Some(1.6810758531919313e+22)),
    ("gamma", 100.5, 9.320963104082716e+156, None),
    ("gamma", 171.5, 9.4833675668248e+307, None),
    ("gamma", -0.5, -3.544907701811032, Some(-0.12935358979554004)),
    ("gamma", -2.0000001, -4999999.546790821, Some(-50000000163656.95)),
    ("gamma", -30.25, -7.120020598361713e-33, Some(-4.6760925421120596e-32)),
    ("erf", 1e-09, 1.1283791670955127e-09, Some(1.1283791670955126)),
    ("erf", 0.1, 0.1124629160182849, Some(1.1171516067889369)),
    ("erf", 0.5, 0.5204998778130465, Some(0.8787825789354448)),
    ("erf", 1.0, 0.8427007929497149, Some(0.4151074974205947)),
    ("erf", 2.0, 0.9953222650189527, Some(0.020666985354092053)),
    ("erf", -3.0, -0.9999779095030014, Some(0.00013925305194674786)),
    ("erf", 6.0, 1.0, Some(2.617301239249265e-16)),
    ("erfc", 1e-09, 0.9999999988716208, Some(-1.1283791670955126)),
    ("erfc", 0.5, 0.4795001221869535, Some(-0.8787825789354448)),
    ("erfc", 1.0, 0.15729920705028513, Some(-0.4151074974205947)),
    ("erfc", 2.0, 0.004677734981047266, Some(-0.020666985354092053)),
    ("erfc", 3.0, 2.209049699858544e-05, Some(-0.00013925305194674786)),
    ("erfc", 5.0, 1.537459794428035e-12, Some(-1.5670866531017336e-11)),
    ("erfc", 10.0, 2.088487583762545e-45, Some(-4.197656231354417e-44)),
    ("erfc", 26.0, 5.663192408856143e-296, Some(-2.9470349932662697e-294)),
    ("erfc", -1.0, 1.8427007929497148, Some(-0.4151074974205947)),
];

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn run(eng: &mut CgrmEngine, cmd: Value) -> Value {
    eng.execute_json(&cmd.to_string())
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    run(eng, json!({"op": "eval", "code": code}))
}

fn declare(eng: &mut CgrmEngine, name: &str, value: f64, err: f64, unit: &str) {
    let res = run(eng, json!({"op": "assert", "s": name, "r": "value", "o": value, "err": err, "unit": unit}));
    assert_eq!(res["ok"], true, "{res}");
}

fn close(got: &Value, want: f64, rel: f64) -> bool {
    got.as_f64().is_some_and(|v| (v - want).abs() <= rel * want.abs())
}

#[test]
fn functions_match_the_reference() {
    let mut eng = engine();
    for &(name, x, value, slope) in REFERENCE {
        let res = calc(&mut eng, &format!("{name}({x:?})"));
        assert!(close(&res["value"], value, 1e-14), "{name}({x}): {res}, expected {value}");
        let node = json!({"t": "un", "op": name, "a": {"t": "num", "v": x}});
        assert_eq!(run(&mut eng, json!({"op": "eval", "expr": node}))["value"], res["value"]);
        if let Some(slope) = slope {
            declare(&mut eng, "x", x, 1e-12, "1");
            let res = calc(&mut eng, &format!("{name}(x)"));
            assert!(close(&res["value"], value, 1e-14), "{name}({x}): {res}");
            assert!(close(&res["partials"]["x"], slope, 1e-12), "{name}({x}): {res}, expected {slope}");
        }
    }
}

#[test]
fn outside_the_domain_is_an_error() {
    for code in [
        "asin(1.0000001)", "acos(-2)", "acosh(0.5)", "atanh(1)", "atanh(-1)", "atan2(0, 0)",
        "gamma(0)", "gamma(-3)", "gamma(172)", "sinh(800)", "cosh(-800)",
    ] {
        let res = calc(&mut engine(), code);
        assert_eq!(res["code"], "ERR_DOMAIN", "{code}: {res}");
    }
}

#[test]
fn uncertainty_where_the_derivative_is_infinite_is_an_error() {
    for (name, x) in [("asin", 1.0), ("acos", -1.0), ("acosh", 1.0)] {
        let mut eng = engine();
        declare(&mut eng, "x", x, 0.01, "1");
        let res = calc(&mut eng, &format!("{name}(x)"));
        assert_eq!(res["code"], "ERR_DOMAIN", "{name}: {res}");
    }
}

#[test]
fn functions_need_a_number_without_unit() {
    let mut eng = engine();
    declare(&mut eng, "L", 0.5, 0.0, "m");
    for (name, ..) in REFERENCE {
        let res = calc(&mut eng, &format!("{name}(L)"));
        assert_eq!(res["code"], "ERR_DIMENSION_MISMATCH", "{name}: {res}");
    }
}

/// Snell's law: sin(t2) = n1 sin(t1) / n2.
#[test]
fn refraction_angle_with_uncertainty() {
    let mut eng = engine();
    declare(&mut eng, "theta", 30.0, 0.5, "deg");
    let res = calc(&mut eng, "asin(1.000293 * sin(theta) / 1.333)");
    let angle = 30f64.to_radians();
    let ratio = 1.000293 * angle.sin() / 1.333;
    let slope = 1.000293 / 1.333 * angle.cos() / (1.0 - ratio * ratio).sqrt();
    assert!(close(&res["value"], ratio.asin(), 1e-14), "{res}");
    assert!(close(&res["err_rss"], slope * 0.5f64.to_radians(), 1e-12), "{res}");
    assert_eq!(res["unit"], "rad");
}

#[test]
fn inverse_angles_say_they_are_in_radians() {
    let mut eng = engine();
    assert_eq!(calc(&mut eng, "a = atan(1)")["unit"], "rad");
    assert_eq!(calc(&mut eng, "a = atan(1); a * 180 / pi")["bound_vars"]["a"]["unit"], "rad");
    assert!(calc(&mut eng, "atan(1) * 180 / pi").get("unit").is_none());
    assert!(calc(&mut eng, "tanh(1)").get("unit").is_none());
}

#[test]
fn atan2_covers_every_quadrant_and_cancels_units() {
    let mut eng = engine();
    declare(&mut eng, "dy", -3.0, 0.1, "cm");
    declare(&mut eng, "dx", -4.0, 0.2, "cm");
    let res = calc(&mut eng, "atan2(dy, dx)");
    assert!(close(&res["value"], (-3f64).atan2(-4.0), 1e-15), "{res}");
    let expected = (0.04 / 0.0025 * 0.001f64).hypot(0.03 / 0.0025 * 0.002);
    assert!(close(&res["err_rss"], expected, 1e-12), "{res}");
    assert_eq!(calc(&mut eng, "atan2(dy, 1)")["code"], "ERR_DIMENSION_MISMATCH");
}

#[test]
fn min_and_max_keep_unit_and_uncertainty() {
    let mut eng = engine();
    declare(&mut eng, "a", 2.0, 0.1, "m");
    declare(&mut eng, "b", 300.0, 2.0, "cm");
    let (low, high) = (calc(&mut eng, "min(a, b)"), calc(&mut eng, "max(a, b, a)"));
    assert_eq!((&low["value"], &low["unit"], &low["err_rss"]), (&json!(2.0), &json!("m"), &json!(0.1)));
    assert_eq!((&high["value"], &high["unit"], &high["err_rss"]), (&json!(3.0), &json!("m"), &json!(0.02)));
    assert_eq!(calc(&mut eng, "max(4, 7, 5)")["value"], 7.0);
    assert_eq!(calc(&mut eng, "min(a, 1)")["code"], "ERR_DIMENSION_MISMATCH");
    declare(&mut eng, "c", 2.0, 0.1, "m");
    let tie = calc(&mut eng, "min(a, c)"); // the smaller of two equal readings
    assert!(close(&tie["err_rss"], 0.1 * (1.0 - 1.0 / std::f64::consts::PI).sqrt(), 0.01), "{tie}");
}

#[test]
fn names_from_other_languages_get_the_right_name() {
    for (wrong, right) in [
        ("arcsin(1)", "asin"),
        ("arctan2(1, 2)", "atan2"),
        ("ln(2)", "log"),
        ("factorial(5)", "gamma(n + 1)"),
    ] {
        let res = calc(&mut engine(), wrong);
        assert_eq!(res["code"], "ERR_SYNTAX", "{res}");
        assert!(res["error"].as_str().unwrap().contains(right), "{res}");
    }
}
