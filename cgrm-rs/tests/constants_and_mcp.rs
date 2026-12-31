//! Built-in constants and units through MCP.
//!
//! The Python package has the same cases in `tests/test_science_kernel.py` and `tests/test_cgrm_mcp.py`.

use cgrm::engine::CgrmEngine;
use cgrm::mcp::handle_rpc_request;
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

fn engine() -> CgrmEngine {
    CgrmEngine::new(CgrmModel::new(16))
}

fn run(eng: &mut CgrmEngine, cmd: Value) -> Value {
    eng.execute_json(&cmd.to_string())
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    run(eng, json!({"op": "eval", "code": code}))
}

fn call_tool(eng: &mut CgrmEngine, name: &str, arguments: Value) -> String {
    let req = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments}
    });
    let res = handle_rpc_request(eng, &req).expect("response");
    res["result"]["content"][0]["text"].as_str().expect("text").to_string()
}

/// NIST, "Fundamental Physical Constants, Complete Listing, 2022 CODATA adjustment",
/// https://physics.nist.gov/cuu/Constants/Table/allascii.txt
#[test]
fn measured_constants_match_the_2022_adjustment() {
    let mut eng = engine();
    for (name, value, err) in [
        ("m_e", 9.1093837139e-31, 2.8e-40),
        ("m_p", 1.67262192595e-27, 5.2e-37),
        ("eps_0", 8.8541878188e-12, 1.4e-21),
        ("mu_0", 1.25663706127e-6, 2.0e-16),
        ("G_grav", 6.67430e-11, 1.5e-15),
    ] {
        let res = calc(&mut eng, name);
        assert_eq!(res["value"].as_f64(), Some(value), "{name}: {res}");
        let sigma: f64 = res["err_rss"].as_f64().expect("err_rss");
        assert!((sigma - err).abs() <= 1e-12 * err, "{name}: {res}");
    }
    for unit in ["Da", "amu"] {
        let res = run(&mut eng, json!({"op": "assert", "s": "m", "r": "mass", "o": 1.0, "unit": unit}));
        assert_eq!(res["value"].as_f64(), Some(1.66053906892e-27), "{res}");
    }
}

#[test]
fn vacuum_constants_are_consistent_with_the_speed_of_light() {
    let res = calc(&mut engine(), "mu_0 * eps_0 * c_0**2");
    assert!((res["value"].as_f64().expect("value") - 1.0).abs() < 1e-10, "{res}");
}

#[test]
fn built_in_constants_cannot_be_overwritten() {
    for cmd in [
        json!({"op": "assert", "s": "c_0", "r": "value", "o": 1.0, "unit": "m/s"}),
        json!({"op": "eval", "code": "c_0 = 1"}),
        json!({"op": "eval", "expr": {"t": "num", "v": 1}, "bind": "c_0"}),
    ] {
        let mut eng = engine();
        let res = run(&mut eng, cmd);
        assert_eq!(res["ok"], false, "{res}");
        assert_eq!(res["code"], "ERR_DOMAIN", "{res}");
        assert!(res["error"].as_str().unwrap().contains("'c_0'"), "{res}");
        assert_eq!(calc(&mut eng, "c_0")["value"], 299792458.0);
    }
}

#[test]
fn mcp_assert_accepts_a_unit() {
    let mut eng = engine();
    let text = call_tool(&mut eng, "cgrm_assert", json!({"s": "L", "r": "len", "o": 145, "err": 0.4, "unit": "cm"}));
    let length: Value = serde_json::from_str(&text).expect("json");
    assert_eq!(length["value"], 1.45);
    assert_eq!(length["unit"], "m");
    let period: Value =
        serde_json::from_str(&call_tool(&mut eng, "cgrm_eval", json!({"code": "2*pi*sqrt(L/g_0)"}))).expect("json");
    assert_eq!(period["unit"], "s");
    let bad = call_tool(&mut eng, "cgrm_eval", json!({"code": "L + 1"}));
    assert!(bad.starts_with("ERR_DIMENSION_MISMATCH"), "{bad}");
}

#[test]
fn mcp_descriptions_explain_units_and_names() {
    let req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"});
    let res = handle_rpc_request(&mut engine(), &req).expect("response");
    let assert_tool = res["result"]["tools"]
        .as_array()
        .and_then(|tools| tools.iter().find(|t| t["name"] == "cgrm_assert"))
        .expect("cgrm_assert")
        .clone();
    assert_eq!(assert_tool["inputSchema"]["properties"]["unit"]["type"], "string");
    let text = assert_tool["description"].as_str().expect("description");
    assert!(text.contains("delta_degC") && text.contains("case-sensitive"), "{text}");
}

#[test]
fn mcp_assert_accepts_a_list_and_eval_fits_it() {
    let mut eng = engine();
    call_tool(&mut eng, "cgrm_assert", json!({"s": "t", "r": "time", "o": [1, 2, 3, 4], "unit": "s"}));
    let data = json!({"s": "d", "r": "distance", "o": [2.0, 4.1, 5.9, 8.0], "err": [0.1, 0.1, 0.2, 0.2], "unit": "m"});
    let stored: Value = serde_json::from_str(&call_tool(&mut eng, "cgrm_assert", data)).expect("json");
    assert_eq!((&stored["kind"], &stored["n"]), (&json!("list"), &json!(4)), "{stored}");
    let text = call_tool(&mut eng, "cgrm_eval", json!({"code": "f = fit_line(t, d)"}));
    let fit: Value = serde_json::from_str(&text).expect("json");
    assert_eq!(fit["bound_vars"]["f_slope"]["unit"], "m/s", "{fit}");
    assert!(fit["notes"].to_string().contains("1/err**2"), "{fit}");
}

#[test]
fn mcp_descriptions_explain_the_functions() {
    let req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"});
    let res = handle_rpc_request(&mut engine(), &req).expect("response");
    let text = res["result"]["tools"].to_string();
    for word in ["asin", "radians", "fit_line", "stdev", "t_test", "notes", "512"] {
        assert!(text.contains(word), "{word}");
    }
}

#[test]
fn counting_words_are_plain_numbers_and_times_have_names() {
    let mut eng = engine();
    for word in ["count", "nuclei", "particles", "photon", "decays"] {
        let res = run(&mut eng, json!({"op": "assert", "s": "n", "r": "v", "o": 1200, "err": 35, "unit": word}));
        assert_eq!((res["ok"].as_bool(), res["value"].as_f64()), (Some(true), Some(1200.0)), "{word}: {res}");
    }
    for (word, seconds) in [("minutes", 60.0), ("hours", 3600.0), ("d", 86400.0), ("days", 86400.0)] {
        let res = run(&mut eng, json!({"op": "assert", "s": "t", "r": "v", "o": 1, "unit": word}));
        assert_eq!((res["value"].as_f64(), res["unit"].as_str()), (Some(seconds), Some("s")), "{word}: {res}");
    }
    assert_eq!(calc(&mut eng, "n + t")["code"], "ERR_DIMENSION_MISMATCH");
    for word in ["kcount", "apples", "parsec", "dd"] {
        let res = run(&mut eng, json!({"op": "assert", "s": "x", "r": "v", "o": 1, "unit": word}));
        assert_eq!(res["code"], "ERR_DIMENSION_MISMATCH", "{word}: {res}");
    }
}

/// Some clients send null for the arguments they leave out.
#[test]
fn mcp_null_arguments_are_left_out() {
    let mut eng = engine();
    let args = json!({"s": "x", "r": "value", "o": 2, "w": null, "err": null, "unit": null});
    let req = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "cgrm_assert", "arguments": args}});
    let res = handle_rpc_request(&mut eng, &req).expect("response");
    let text = res["result"]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("\"ok\":true"), "{text}");
}
