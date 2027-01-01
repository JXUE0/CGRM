//! Native JSON-RPC 2.0 MCP server over stdio (zero external async runtime required).

use std::io::{self, BufRead, Write};

use serde_json::{json, Value};

use crate::engine::CgrmEngine;

fn format_tool_result(res: &Value) -> String {
    if !res["ok"].as_bool().unwrap_or(false) {
        return res["error"]
            .as_str()
            .unwrap_or("ERR_DOMAIN: Unknown execution failure.")
            .to_string();
    }
    res.to_string()
}

fn tools_schema() -> Value {
    json!([
        {
            "name": "cgrm_assert",
            "description": "Assert a relational triple (s, r, o) into float64 Sherman-Morrison memory, or bind a float64 scalar when o is numeric. A scalar takes an optional SI unit ('cm', 'kg', 'm/s^2', 'eV') and measurement uncertainty err, in the same unit. For data, o is a list of up to 512 numbers that share the unit, and err is one number or one per value. Variable names are case-sensitive: M and m are two variables. 'degC' and 'K' are absolute temperatures; for a change in temperature use 'delta_degC' or 'delta_K'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "s": { "type": "string" },
                    "r": { "type": "string" },
                    "o": { "oneOf": [
                        { "type": "string" },
                        { "type": "number" },
                        { "type": "array", "items": { "type": "number" }, "minItems": 1, "maxItems": 512 }
                    ] },
                    "w": { "type": "number", "default": 1.0 },
                    "err": { "oneOf": [
                        { "type": "number", "minimum": 0.0 },
                        { "type": "array", "items": { "type": "number", "minimum": 0.0 }, "maxItems": 512 }
                    ] },
                    "unit": { "type": "string", "maxLength": 64 }
                },
                "required": ["s", "r", "o"]
            }
        },
        {
            "name": "cgrm_query",
            "description": "Query CGRM memory (axioms, scalars, Sherman-Morrison, Clifford rotors). Use '?' for 1 or 2 unknown terms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "s": { "type": "string" },
                    "r": { "type": "string" },
                    "o": { "type": "string" },
                    "top_k": { "type": "integer", "default": 3, "minimum": 1, "maximum": 10 }
                },
                "required": ["s", "r", "o"]
            }
        },
        {
            "name": "cgrm_eval",
            "description": "Evaluate an exact float64 / Cl(0,0,1) dual / u32 bitwise expression via JSON AST ('expr') OR compact DSL ('code', with optional bounded 'repeat' 1..1024, 'trace', 'bind'). Write each variable name exactly as it was declared: names are case-sensitive. With repeat > 1, 'i' is the loop counter. Functions: sqrt, exp, log (natural), log10, sin, cos, tan, asin, acos, atan, atan2(y, x), sinh, cosh, tanh, asinh, acosh, atanh, gamma, erf, erfc, abs, min, max, molar_mass(H2O), solve(expr, var, x0), integrate(expr, var, a, b). Angles are in radians. Lists of data: len, sum, mean, median, stdev and variance (sample), pstdev and pvariance (population), sem(x), x[0], and 2*x or x*y value by value. Fits: f = fit_line(x, y) creates f_slope and f_intercept; f = fit_poly(x, y, 2) creates f_c0, f_c1, f_c2; f = fit_curve(y, A*exp(-k*x), A=1, k=0.1) needs starting values and creates f_A and f_k. An err on y weighs the points. Tests give p: t_test(a, b), t_test(a, mean), t_test_pooled, t_test_paired, chi2_test(observed, expected), anova(a, b, c). Known laws: law(pendulum, g, L=L, T=T) solves a law of the library for g, and law(pendulum, g, f) takes it from the line f = fit_line(L, T**2). Prefer it to writing the formula. law(\"pendulum period\") without values says which laws are near those words, with their symbols. 'notes' in the result says what it assumes: report it. 'nonlinear' appears when the formula bends within the err of its inputs: report its interval_95 instead of value ± err_rss.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "expr": { "type": "object" },
                    "code": { "type": "string" },
                    "trace": { "type": "boolean", "default": false },
                    "bind": { "type": "string" },
                    "repeat": { "type": "integer", "default": 1, "minimum": 1, "maximum": 1024 }
                }
            }
        },
        {
            "name": "cgrm_state",
            "description": "Inspect CGRM memory stats/entities, verify byte-exact Sherman-Morrison replay (verify), or clear dynamic session state.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list_entities", "clear", "stats", "verify"] }
                },
                "required": ["action"]
            }
        }
    ])
}

pub fn handle_rpc_request(engine: &mut CgrmEngine, req: &Value) -> Option<Value> {
    let method = req.get("method")?.as_str()?;
    let id = req.get("id").cloned();

    // JSON-RPC notifications have no id and expect no response
    if method.starts_with("notifications/") || id.is_none() {
        return None;
    }
    let id = id.unwrap();

    let result = match method {
        "initialize" => json!({
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "cgrm-rs", "version": env!("CARGO_PKG_VERSION") }
        }),
        "ping" => json!({}),
        "tools/list" => json!({ "tools": tools_schema() }),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or(json!({}));
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let mut args = params.get("arguments").cloned().unwrap_or(json!({}));
            // Some clients send null for the arguments they leave out.
            if let Some(given) = args.as_object_mut() {
                given.retain(|_, v| !v.is_null());
            }

            let payload = match name {
                "cgrm_assert" => {
                    let mut p = json!({
                        "op": "assert",
                        "s": args.get("s").cloned().unwrap_or(Value::Null),
                        "r": args.get("r").cloned().unwrap_or(Value::Null),
                        "o": args.get("o").cloned().unwrap_or(Value::Null),
                        "w": args.get("w").cloned().unwrap_or(json!(1.0))
                    });
                    if let Some(ev) = args.get("err") {
                        p["err"] = ev.clone();
                    }
                    if let Some(u) = args.get("unit") {
                        p["unit"] = u.clone();
                    }
                    p
                }
                "cgrm_query" => json!({
                    "op": "query",
                    "s": args.get("s").cloned().unwrap_or(Value::Null),
                    "r": args.get("r").cloned().unwrap_or(Value::Null),
                    "o": args.get("o").cloned().unwrap_or(Value::Null),
                    "top_k": args.get("top_k").cloned().unwrap_or(json!(3))
                }),
                "cgrm_eval" => {
                    let mut p = json!({ "op": "eval" });
                    if let Some(e) = args.get("expr") { p["expr"] = e.clone(); }
                    if let Some(c) = args.get("code") { p["code"] = c.clone(); }
                    if let Some(t) = args.get("trace") { p["trace"] = t.clone(); }
                    if let Some(b) = args.get("bind") { p["bind"] = b.clone(); }
                    if let Some(r) = args.get("repeat") { p["repeat"] = r.clone(); }
                    p
                }
                "cgrm_state" => json!({
                    "op": "state",
                    "action": args.get("action").cloned().unwrap_or(Value::Null)
                }),
                _ => {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": format!("Unknown tool: {name}") }
                    }));
                }
            };

            let exec_res = engine.execute_json(&payload.to_string());
            let text = format_tool_result(&exec_res);
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            })
        }
        _ => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {method}") }
            }));
        }
    };

    Some(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    }))
}

pub fn run_stdio_server(engine: &mut CgrmEngine) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(out, "{err}")?;
                out.flush()?;
                continue;
            }
        };
        if let Some(resp) = handle_rpc_request(engine, &req) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
