//! CGRM Backpack Proxy: transparent OpenAI-compatible HTTP sidecar with passive/active routing.
//!
//! - Passive fast-path (non-scientific chat): forwards directly to upstream with 0 extra tokens.
//! - Active backpack path (physics/chemistry/math/units/bitwise): injects a compact 1-line
//!   <cgrm>...</cgrm> verifier instruction, intercepts tool blocks in-memory in microseconds
//!   (SI units, CODATA 2022, IUPAC molar_mass, Cl(0,0,1) dual error theory, solve, integrate),
//!   and feeds verified <res>...</res> results back to the LLM for self-correction and final reply.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::engine::CgrmEngine;
use crate::model::CgrmModel;

const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_BACKPACK_ROUNDS: usize = 4;

const BACKPACK_SYSTEM_PROMPT: &str = "\
You have the CGRM exact scientific verifier attached. NEVER compute physics, chemistry, or math in your head and NEVER write Python code or <res> tags. \
Your ONLY job on turn 1 is to output a valid JSON array inside <cgrm>...</cgrm> and STOP immediately. \
Commands:\n\
- Bind value with SI unit & optional error: {\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"}\n\
- Evaluate in exact float64/SI: {\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}\n\
- Names are case-sensitive: M and m are two variables. Write each name exactly as you declared it.\n\
- degC and K are absolute temperatures. For a change in temperature use delta_degC or delta_K.\n\
Built-in SI constants (read-only): pi, c_0, h_planck, hbar, k_B, N_A, R_gas, e_charge, G_grav, g_0. \
Built-in functions: molar_mass(N2), solve(expr,var,x0), integrate(expr,var,a,b), sqrt, exp, log (natural), log10, \
sin, cos, tan, asin, acos, atan, atan2(y,x), sinh, cosh, tanh, gamma, erf, abs, min, max. Angles are in radians.\n\
Example output:\n\
<cgrm>[{\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"},{\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}]</cgrm>\n\
After you receive <res>...</res>, write your concise final answer using ONLY the verified numbers and SI units.";

/// Added to the prompt only when the question has data, so that other questions do not pay for it.
const DATA_PROMPT: &str = "\
Lists of data share one unit; err is optional, one number or one per value: \
{\"op\":\"assert\",\"s\":\"x\",\"r\":\"v\",\"o\":[1.2,1.4,1.3],\"err\":0.1,\"unit\":\"s\"}\n\
- Summaries: mean(x), median(x), stdev(x) (sample), pstdev(x) (population), sem(x), sum(x*y), len(x).\n\
- Fits: f = fit_line(x, y) creates f_slope and f_intercept. f = fit_poly(x, y, 2) creates f_c0, f_c1, f_c2. \
f = fit_curve(y, A*exp(-k*x), A=1, k=0.1) needs starting values and creates f_A and f_k.\n\
- Tests give p: t_test(a, b), t_test(a, mean), t_test_paired(a, b), chi2_test(observed, expected), anova(a, b, c).\n\
Example: <cgrm>[{\"op\":\"assert\",\"s\":\"t\",\"r\":\"v\",\"o\":[1,2,3],\"unit\":\"s\"},{\"op\":\"assert\",\"s\":\"d\",\"r\":\"v\",\"o\":[2.1,3.9,6.2],\"unit\":\"m\"},{\"op\":\"eval\",\"code\":\"f = fit_line(t, d)\"}]</cgrm>\n\
In the final answer say what \"notes\" says the result assumes.";

/// Words that ask for statistics, in English and Spanish.
const DATA_KEYWORDS: &[&str] = &[
    "standard deviation", "standard error", "regression", "least squares", "best fit", "fit a line", "fit a curve",
    "t-test", "t test", "p-value", "p value", "chi-square", "chi square", "anova", "data points", "measurements",
    "desviación estándar", "desviacion estandar", "desviación típica", "desviacion tipica", "error estándar", "error estandar", "regresión", "regresion", "mínimos cuadrados",
    "minimos cuadrados", "ajuste lineal", "ajusta una", "valor p", "chi-cuadrado", "chi cuadrado", "mediciones",
];

/// Whether a question needs lists of data: it asks for statistics, or it has four numbers in a row.
pub fn needs_data_tools(text: &str) -> bool {
    let low = text.to_lowercase();
    if DATA_KEYWORDS.iter().any(|kw| low.contains(kw)) {
        return true;
    }
    let mut in_a_row = 0;
    for word in low.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '[' | ']' | '(' | ')')) {
        if word.is_empty() {
            continue;
        }
        in_a_row = if word.trim_end_matches('.').parse::<f64>().is_ok() { in_a_row + 1 } else { 0 };
        if in_a_row == 4 {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub upstream: String,
    pub port: u16,
    pub always_active: bool,
}

fn system_prompt(question: &str) -> String {
    if needs_data_tools(question) {
        format!("{BACKPACK_SYSTEM_PROMPT}\n{DATA_PROMPT}")
    } else {
        BACKPACK_SYSTEM_PROMPT.to_string()
    }
}

/// Deterministic zero-LLM router: decides whether a user prompt benefits from the CGRM backpack.
pub fn needs_cgrm_backpack(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let low = trimmed.to_lowercase();
    if low.contains("<cgrm>") || low.contains("±") || low.contains("+/-") {
        return true;
    }

    // High-signal scientific / mathematical keywords (English & Spanish)
    const KEYWORDS: &[&str] = &[
        "calculate", "compute", "evaluate", "solve", "integrate", "integral", "derivative",
        "molar mass", "molar_mass", "stoichiometry", "uncertainty", "error propagation",
        "error theory", "pendulum", "wavelength", "photon", "rms speed", "kelvin", "celsius",
        "degc", "codata", "sha-256", "sha256", "rotr32", "bitwise", "0x", "ph of",
        "calcula", "resuelve", "integra", "incertidumbre", "masa molar", "longitud de onda",
        "péndulo", "pendulo", "velocidad rms", "propagación de error", "propagacion de error",
    ];
    if KEYWORDS.iter().any(|kw| low.contains(kw)) || needs_data_tools(trimmed) {
        return true;
    }

    // Numeric expression or measurement with SI unit
    let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
    if !has_digit {
        return false;
    }
    let has_math_op = trimmed.contains('+')
        || trimmed.contains('*')
        || trimmed.contains('/')
        || trimmed.contains('^')
        || trimmed.contains('=');
    if has_math_op {
        return true;
    }
    const UNIT_MARKERS: &[&str] = &[
        " m/s", " km", " cm", " mm", " nm", " kg", " mol", " ev", " hz", " pa", " atm",
        " k ", " j ", " w ", " n ", " v ", " ohm", " rad", " deg",
    ];
    let padded = format!(" {low} ");
    UNIT_MARKERS.iter().any(|u| padded.contains(u))
}

/// Extract all `<cgrm>...</cgrm>` inner blocks from an assistant message (also tolerates unclosed `<cgrm>[...]` if cut by stop token).
pub fn extract_cgrm_blocks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<cgrm>") {
        let after = &rest[start + 6..];
        if let Some(end) = after.find("</cgrm>") {
            let inner = after[..end].trim();
            if !inner.is_empty() {
                out.push(inner.to_string());
            }
            rest = &after[end + 7..];
        } else {
            let inner = after.trim();
            if !inner.is_empty() {
                out.push(inner.to_string());
            }
            break;
        }
    }
    out
}

/// Execute all JSON commands found in `<cgrm>` blocks against an ephemeral in-memory CGRM engine.
pub fn execute_cgrm_blocks(eng: &mut CgrmEngine, blocks: &[String]) -> (Vec<Value>, f64) {
    let t0 = Instant::now();
    let mut results = Vec::new();
    for block in blocks {
        let cleaned = block
            .trim()
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        if let Ok(parsed) = serde_json::from_str::<Value>(cleaned) {
            if let Some(arr) = parsed.as_array() {
                for item in arr {
                    results.push(eng.execute_json(&item.to_string()));
                }
            } else {
                results.push(eng.execute_json(&parsed.to_string()));
            }
        } else {
            // Fallback: try line-delimited JSON objects
            let mut any = false;
            for line in cleaned.lines() {
                let l = line.trim();
                if l.starts_with('{') && l.ends_with('}') {
                    any = true;
                    results.push(eng.execute_json(l));
                }
            }
            if !any {
                results.push(json!({
                    "ok": false,
                    "code": "ERR_SYNTAX",
                    "error": "ERR_SYNTAX: Invalid JSON inside <cgrm>...</cgrm>. Emit a valid JSON object or array of commands."
                }));
            }
        }
    }
    (results, t0.elapsed().as_secs_f64() * 1000.0)
}

fn last_user_text(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(|r| r.as_str()) == Some("user") {
            if let Some(s) = msg.get("content").and_then(|c| c.as_str()) {
                return s.to_string();
            }
            if let Some(parts) = msg.get("content").and_then(|c| c.as_array()) {
                let joined: Vec<&str> = parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .collect();
                return joined.join("\n");
            }
        }
    }
    String::new()
}

fn call_upstream_json(
    agent: &ureq::Agent,
    url: &str,
    auth: Option<&str>,
    body: &Value,
) -> Result<(u16, Value), String> {
    let mut req = agent.post(url).set("Content-Type", "application/json");
    if let Some(a) = auth {
        req = req.set("Authorization", a);
    }
    match req.send_json(body.clone()) {
        Ok(resp) => {
            let status = resp.status();
            let val: Value = resp
                .into_json()
                .map_err(|e| format!("Failed to parse upstream JSON: {e}"))?;
            Ok((status, val))
        }
        Err(ureq::Error::Status(code, resp)) => {
            let txt = resp.into_string().unwrap_or_default();
            let val = serde_json::from_str(&txt)
                .unwrap_or_else(|_| json!({"error": {"message": txt, "status": code}}));
            Ok((code, val))
        }
        Err(ureq::Error::Transport(t)) => Err(format!("Upstream transport error: {t}")),
    }
}

fn format_as_openai_sse(resp: &Value) -> String {
    let id = resp
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("chatcmpl-cgrm");
    let model = resp
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("cgrm-backpack");
    let content = resp
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let chunk1 = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": content },
            "finish_reason": Value::Null
        }]
    });
    let chunk2 = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }]
    });
    format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n")
}

fn is_loopback_origin(origin: &str) -> bool {
    let low = origin.trim().to_ascii_lowercase();
    low == "http://localhost"
        || low == "http://127.0.0.1"
        || low.starts_with("http://localhost:")
        || low.starts_with("http://127.0.0.1:")
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    cors_origin: Option<&str>,
) {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        502 => "Bad Gateway",
        _ => "Error",
    };
    let cors_headers = match cors_origin {
        Some(orig) if is_loopback_origin(orig) => format!(
            "Access-Control-Allow-Origin: {orig}\r\n\
             Vary: Origin\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        ),
        _ => String::new(),
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         {cors_headers}\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_client(mut stream: TcpStream, cfg: Arc<ProxyConfig>, agent: Arc<ureq::Agent>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_response(&mut stream, 400, "application/json", b"{\"error\":\"Malformed HTTP request\"}", None);
        return;
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_length: usize = 0;
    let mut auth_header: Option<String> = None;
    let mut origin_header: Option<String> = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vv = v.trim();
            if kl == "content-length" {
                content_length = vv.parse().unwrap_or(0);
            } else if kl == "authorization" {
                auth_header = Some(vv.to_string());
            } else if kl == "origin" {
                origin_header = Some(vv.to_string());
            }
        }
    }
    let cors_origin = origin_header.as_deref();

    // Reject cross-origin browser requests from non-loopback origins
    if let Some(orig) = cors_origin {
        if !is_loopback_origin(orig) {
            write_http_response(
                &mut stream,
                403,
                "application/json",
                b"{\"error\":\"Cross-origin access to local CGRM proxy is forbidden.\"}",
                None,
            );
            return;
        }
    }

    if method == "OPTIONS" {
        write_http_response(&mut stream, 204, "text/plain", b"", cors_origin);
        return;
    }

    // Strict route allowlist (prevents path traversal or arbitrary upstream forwarding)
    let allowed_route = matches!(
        (method, path),
        ("GET", "/") | ("GET", "/health") | ("GET", "/v1/models") | ("POST", "/v1/chat/completions")
    );
    if !allowed_route || path.contains("..") {
        write_http_response(&mut stream, 404, "application/json", b"{\"error\":\"Route not allowed on CGRM proxy.\"}", cors_origin);
        return;
    }

    if method == "GET" && (path == "/" || path == "/health") {
        let body = json!({
            "ok": true,
            "service": "cgrm-backpack-proxy",
            "mode": "headless",
            "version": env!("CARGO_PKG_VERSION"),
            "upstream": cfg.upstream,
            "always_active": cfg.always_active
        })
        .to_string();
        write_http_response(&mut stream, 200, "application/json", body.as_bytes(), cors_origin);
        return;
    }

    let upstream_base = cfg.upstream.trim_end_matches('/');
    let upstream_path = if upstream_base.ends_with("/v1") && path.starts_with("/v1/") {
        &path[3..]
    } else {
        path
    };
    let target_url = format!("{upstream_base}{upstream_path}");

    // Passthrough GET /v1/models
    if method == "GET" {
        let mut req = agent.get(&target_url);
        if let Some(ref a) = auth_header {
            req = req.set("Authorization", a);
        }
        match req.call() {
            Ok(resp) => {
                let status = resp.status();
                let ct = resp.content_type().to_string();
                let mut buf = Vec::new();
                let _ = resp.into_reader().take(MAX_BODY_BYTES as u64).read_to_end(&mut buf);
                write_http_response(&mut stream, status, &ct, &buf, cors_origin);
            }
            Err(ureq::Error::Status(code, resp)) => {
                let txt = resp.into_string().unwrap_or_default();
                write_http_response(&mut stream, code, "application/json", txt.as_bytes(), cors_origin);
            }
            Err(e) => {
                let body = json!({"error": {"message": format!("Upstream error: {e}")}}).to_string();
                write_http_response(&mut stream, 502, "application/json", body.as_bytes(), cors_origin);
            }
        }
        return;
    }

    if content_length > MAX_BODY_BYTES {
        write_http_response(&mut stream, 413, "application/json", b"{\"error\":\"Body exceeds 2 MiB limit\"}", cors_origin);
        return;
    }
    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_http_response(&mut stream, 400, "application/json", b"{\"error\":\"Incomplete request body\"}", cors_origin);
        return;
    }

    let mut payload: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            let body = json!({"error": {"message": format!("Invalid JSON body: {e}")}}).to_string();
            write_http_response(&mut stream, 400, "application/json", body.as_bytes(), cors_origin);
            return;
        }
    };

    let mode_override = payload
        .as_object_mut()
        .and_then(|obj| obj.remove("cgrm_mode"))
        .and_then(|v| v.as_str().map(|s| s.to_string()));

    let messages = payload
        .get("messages")
        .and_then(|m| m.as_array())
        .cloned()
        .unwrap_or_default();
    let user_prompt = last_user_text(&messages);
    let active = match mode_override.as_deref() {
        Some("off") => false,
        Some("always") => true,
        _ => cfg.always_active || needs_cgrm_backpack(&user_prompt),
    };

    // 1. PASSIVE FAST-PATH (0 extra tokens, raw upstream response including streaming)
    if !active {
        let forward_bytes = if mode_override.is_some() {
            payload.to_string().into_bytes()
        } else {
            body_bytes
        };
        let mut req = agent.post(&target_url).set("Content-Type", "application/json");
        if let Some(ref a) = auth_header {
            req = req.set("Authorization", a);
        }
        match req.send_bytes(&forward_bytes) {
            Ok(resp) => {
                let status = resp.status();
                let ct = resp.content_type().to_string();
                let mut buf = Vec::new();
                let _ = resp.into_reader().take(MAX_BODY_BYTES as u64).read_to_end(&mut buf);
                write_http_response(&mut stream, status, &ct, &buf, cors_origin);
            }
            Err(ureq::Error::Status(code, resp)) => {
                let txt = resp.into_string().unwrap_or_default();
                write_http_response(&mut stream, code, "application/json", txt.as_bytes(), cors_origin);
            }
            Err(e) => {
                let body = json!({"error": {"message": format!("Upstream error: {e}")}}).to_string();
                write_http_response(&mut stream, 502, "application/json", body.as_bytes(), cors_origin);
            }
        }
        return;
    }

    // 2. ACTIVE BACKPACK PATH (in-memory CGRM scientific verification loop)
    let client_wants_stream = payload
        .get("stream")
        .and_then(|s| s.as_bool())
        .unwrap_or(false);
    payload["stream"] = json!(false);

    let mut conv_messages = Vec::with_capacity(messages.len() + 4);
    conv_messages.push(json!({"role": "system", "content": system_prompt(&user_prompt)}));
    conv_messages.extend(messages);

    let mut eng = CgrmEngine::new(CgrmModel::new(16));
    let mut total_cgrm_ms = 0.0f64;
    let mut total_cgrm_calls = 0usize;
    let mut rounds_used = 0usize;
    let mut trace_steps: Vec<Value> = Vec::new();
    let mut final_resp = json!({});

    for round in 1..=MAX_BACKPACK_ROUNDS {
        rounds_used = round;
        payload["messages"] = Value::Array(conv_messages.clone());
        let (status, resp) = match call_upstream_json(&agent, &target_url, auth_header.as_deref(), &payload) {
            Ok(r) => r,
            Err(e) => {
                let body = json!({"error": {"message": e}}).to_string();
                write_http_response(&mut stream, 502, "application/json", body.as_bytes(), cors_origin);
                return;
            }
        };
        if status != 200 {
            let body = resp.to_string();
            write_http_response(&mut stream, status, "application/json", body.as_bytes(), cors_origin);
            return;
        }
        let assistant_text = resp
            .pointer("/choices/0/message/content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        let blocks = extract_cgrm_blocks(&assistant_text);
        if blocks.is_empty() || round == MAX_BACKPACK_ROUNDS {
            final_resp = resp;
            break;
        }
        let (results, dt_ms) = execute_cgrm_blocks(&mut eng, &blocks);
        total_cgrm_ms += dt_ms;
        total_cgrm_calls += results.len();
        trace_steps.push(json!({
            "round": round,
            "blocks": blocks,
            "results": results,
            "cgrm_ms": (dt_ms * 10000.0).round() / 10000.0
        }));

        conv_messages.push(json!({"role": "assistant", "content": assistant_text}));
        let res_json = serde_json::to_string(&results).unwrap_or_else(|_| "[]".into());
        conv_messages.push(json!({
            "role": "user",
            "content": format!(
                "<res>{res_json}</res>\nIf any command returned ok=false, emit a corrected <cgrm>...</cgrm> block; otherwise write your final answer using the exact verified values and units above."
            )
        }));
    }

    if let Some(obj) = final_resp.as_object_mut() {
        obj.insert(
            "x_cgrm_backpack".into(),
            json!({
                "active": true,
                "rounds": rounds_used,
                "cgrm_calls": total_cgrm_calls,
                "cgrm_ms": (total_cgrm_ms * 10000.0).round() / 10000.0,
                "trace": trace_steps
            }),
        );
    }

    if client_wants_stream {
        let sse = format_as_openai_sse(&final_resp);
        write_http_response(&mut stream, 200, "text/event-stream; charset=utf-8", sse.as_bytes(), cors_origin);
    } else {
        let body = final_resp.to_string();
        write_http_response(&mut stream, 200, "application/json", body.as_bytes(), cors_origin);
    }
}

pub fn run_proxy_server(cfg: ProxyConfig) -> Result<(), String> {
    let bind_addr = format!("127.0.0.1:{}", cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind CGRM backpack proxy on {bind_addr}: {e}"))?;
    eprintln!(
        "[cgrm-rs] Backpack Proxy v{} listening on http://{bind_addr}/v1 -> upstream {} (always_active={})",
        env!("CARGO_PKG_VERSION"),
        cfg.upstream,
        cfg.always_active
    );
    let cfg_arc = Arc::new(cfg);
    let agent = Arc::new(
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(120))
            .build(),
    );

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let c = Arc::clone(&cfg_arc);
                let a = Arc::clone(&agent);
                thread::spawn(move || handle_client(stream, c, a));
            }
            Err(e) => eprintln!("[cgrm-rs] accept error: {e}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_prompt_example_runs_and_explains_names_and_temperature_changes() {
        let mut eng = CgrmEngine::new(CgrmModel::new(16));
        let example = BACKPACK_SYSTEM_PROMPT.split("Example output:").nth(1).expect("example");
        let (results, _) = execute_cgrm_blocks(&mut eng, &extract_cgrm_blocks(example));
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r["ok"] == true), "{results:?}");
        assert_eq!(results[1]["unit"], "s");
        for rule in ["case-sensitive", "delta_degC", "delta_K"] {
            assert!(BACKPACK_SYSTEM_PROMPT.contains(rule), "{rule}");
        }
    }

    #[test]
    fn data_prompt_example_runs() {
        let mut eng = CgrmEngine::new(CgrmModel::new(16));
        let (results, _) = execute_cgrm_blocks(&mut eng, &extract_cgrm_blocks(DATA_PROMPT));
        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|r| r["ok"] == true), "{results:?}");
        assert_eq!(results[2]["bound_vars"]["f_slope"]["unit"], "m/s");
        assert!(results[2]["notes"].to_string().contains("scatter"));
    }

    #[test]
    fn data_instructions_go_only_with_questions_about_data() {
        for question in [
            "Times 1, 2, 3, 4 s and distances 2.1, 3.9, 6.2, 8.0 m. What is the speed?",
            "Is the difference significant? Use a t-test.",
            "Calcula la desviación estándar de 3 y 5",
            "Fit a line to [1.5, 2.5, 3.5, 4.75]",
        ] {
            assert!(needs_cgrm_backpack(question) && system_prompt(question).contains("fit_line"), "{question}");
        }
        for question in ["Pendulum L = 145 +/- 0.4 cm, find period T.", "What do you mean by social media?", "Add 1, 2, 3"] {
            assert!(!system_prompt(question).contains("fit_line"), "{question}");
        }
        assert!(!needs_cgrm_backpack("What do you mean by social media?"));
    }
}
