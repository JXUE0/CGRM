use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cgrm::engine::CgrmEngine;
use cgrm::mcp;
use cgrm::model::CgrmModel;

const LAB: &str = "https://github.com/Xue-Studios/CGRM-Lab";
const AGENT_SETUP: &str = "https://github.com/Xue-Studios/CGRM#in-your-agent";

fn load_model_from_dir(dir: &Path) -> (CgrmModel, f64) {
    let bin = dir.join("cgrm_vault.bin");
    let meta = dir.join("cgrm_meta.json");
    let t0 = Instant::now();
    if bin.exists() && meta.exists() {
        match CgrmModel::load_exported(&bin, &meta) {
            Ok(m) => return (m, t0.elapsed().as_secs_f64() * 1000.0),
            Err(e) => eprintln!("[cgrm-rs] WARN: {e}; starting with empty vault."),
        }
    }
    (CgrmModel::new(128), t0.elapsed().as_secs_f64() * 1000.0)
}

fn print_usage() {
    println!("CGRM v{} — Deterministic IEEE-754 float64 Scientific Verifier", env!("CARGO_PKG_VERSION"));
    println!("For AI agents, which start it by themselves:");
    println!("  cgrm mcp                               MCP server over stdio");
    println!("  cgrm exec '<json-command-or-array>'    run commands and print the results");
    println!("How to connect an agent: {AGENT_SETUP}");
    println!("Program with a window: {LAB}");
}

/// Says where to go for a command that older versions had.
fn removed_command(name: &str) -> Option<String> {
    let instead = match name {
        "proxy" | "ui" => format!("For a local model, or a program with a window, use CGRM-Lab: {LAB}"),
        "init" => format!("The settings to paste in your agent are in {AGENT_SETUP}"),
        "bench" => "Nothing replaces it.".to_string(),
        _ => return None,
    };
    Some(format!("`cgrm {name}` was removed in version 1.3.0. {instead}"))
}

/// Whether a double click started this process, so that its window closes, unread, when it ends.
///
/// Windows then opens a console that belongs only to this process. A terminal or a script shares its own
/// console, a hidden one has no window, and piped input or output is not a terminal: none of them may wait.
#[cfg(windows)]
fn opened_with_double_click() -> bool {
    use std::io::IsTerminal;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(ids: *mut u32, length: u32) -> u32;
        fn GetConsoleWindow() -> *mut std::ffi::c_void;
    }
    let mut ids = [0u32; 2];
    // SAFETY: the buffer has the length given, and neither function keeps the pointer.
    let alone = unsafe { GetConsoleProcessList(ids.as_mut_ptr(), 2) == 1 && !GetConsoleWindow().is_null() };
    alone && std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

#[cfg(not(windows))]
fn opened_with_double_click() -> bool {
    false
}

fn explain_double_click() {
    println!("CGRM v{} works, but there is nothing to do in this window.", env!("CARGO_PKG_VERSION"));
    println!("This program is for AI agents, such as Claude or Cursor, which start it by themselves.");
    println!();
    println!("To use CGRM yourself, get CGRM-Lab:");
    println!("  {LAB}");
    println!("To connect it to your agent:");
    println!("  {AGENT_SETUP}");
    println!();
    println!("Press Enter to close this window.");
    let _ = std::io::stdin().read_line(&mut String::new());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(mode) = args.get(1).map(|s| s.as_str()) else {
        if opened_with_double_click() {
            explain_double_click();
        } else {
            print_usage();
        }
        return;
    };

    let weights_dir = env::var("CGRM_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    match mode {
        "-h" | "--help" | "help" => print_usage(),
        "mcp" => {
            let (model, load_ms) = load_model_from_dir(&weights_dir);
            eprintln!(
                "[cgrm-rs] v{} MCP stdio ready (loaded vault={} rotors={} in {:.1} ms)",
                env!("CARGO_PKG_VERSION"),
                model.vocab.len(),
                model.rotors.len(),
                load_ms
            );
            let mut eng = CgrmEngine::new(model);
            if let Err(e) = mcp::run_stdio_server(&mut eng) {
                eprintln!("[cgrm-rs] stdio error: {e}");
                std::process::exit(1);
            }
        }
        "exec" => {
            let Some(raw) = args.get(2) else {
                eprintln!("Usage: cgrm exec '<json-command-or-array>'");
                std::process::exit(2);
            };
            let (model, _) = load_model_from_dir(&weights_dir);
            let mut eng = CgrmEngine::new(model);
            if let Ok(serde_json::Value::Array(items)) = serde_json::from_str::<serde_json::Value>(raw) {
                let results: Vec<serde_json::Value> = items
                    .iter()
                    .map(|item| eng.execute_json(&item.to_string()))
                    .collect();
                println!("{}", serde_json::Value::Array(results));
            } else {
                println!("{}", eng.execute_json(raw));
            }
        }
        other => {
            match removed_command(other) {
                Some(message) => eprintln!("{message}"),
                None => print_usage(),
            }
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cgrm::mcp::handle_rpc_request;
    use cgrm::schema::strip_accents;
    use serde_json::json;

    fn seeded_engine() -> CgrmEngine {
        let mut m = CgrmModel::new(16);
        for w in ["agua", "líquido", "sólido", "fuego", "vapor", "hielo", "velocidad", "oxígeno", "niño"] {
            let v = m.deterministic_vec(w);
            m.add_base_concept(w, v);
        }
        m.axioms_index.insert("agua".into(), vec![("HasProperty".into(), "líquido".into())]);
        m.axioms_index.insert("líquido".into(), vec![("Antonym".into(), "sólido".into())]);
        m.axioms_index.insert("sólido".into(), vec![("Antonym".into(), "líquido".into())]);
        CgrmEngine::new(m)
    }

    #[test]
    fn test_strip_accents_preserves_enie() {
        assert_eq!(strip_accents("oxígeno"), "oxigeno");
        assert_eq!(strip_accents("niño"), "niño");
        assert_eq!(strip_accents("Ñandú"), "Ñandu");
        let eng = seeded_engine();
        assert_eq!(eng.model.resolve_word("oxigeno").as_deref(), Some("oxígeno"));
        assert_eq!(eng.model.resolve_word("nino"), None);
    }

    #[test]
    fn test_sherman_morrison_and_boros_one_bit_tamper() {
        let mut eng = seeded_engine();
        for (s, o) in [("c1", "e1"), ("c2", "e2"), ("c3", "e3"), ("c4", "e4"), ("c5", "e5")] {
            let r = eng.execute_json(&json!({"op":"assert","s":s,"r":"Causes","o":o}).to_string());
            assert_eq!(r["ok"], true);
        }
        for (s, o) in [("c1", "e1"), ("c2", "e2"), ("c3", "e3"), ("c4", "e4"), ("c5", "e5")] {
            let rec = eng.model.recall_64(s, "Causes", 1);
            assert_eq!(rec[0].0, o);
            assert!(rec[0].1 > 0.95);
        }

        let v_ok = eng.execute_json(&json!({"op":"state","action":"verify"}).to_string());
        assert_eq!(v_ok["verified"], true);
        assert_eq!(v_ok["replay_steps"], 5);

        // Flip 1 bit (LSB) of W_fast_64[0]
        eng.model.w_fast_64[0] = f64::from_bits(eng.model.w_fast_64[0].to_bits() ^ 1);
        let v_bad = eng.execute_json(&json!({"op":"state","action":"verify"}).to_string());
        assert_eq!(v_bad["verified"], false);
        assert_eq!(v_bad["w_fast_match"], false);
    }

    #[test]
    fn test_epistemic_base_antonym_and_session_contradiction() {
        let mut eng = seeded_engine();
        let bad_base = eng.execute_json(&json!({"op":"assert","s":"agua","r":"HasProperty","o":"sólido"}).to_string());
        assert_eq!(bad_base["ok"], false);
        assert_eq!(bad_base["code"], "ERR_CONTRADICTION");

        assert_eq!(eng.execute_json(&json!({"op":"assert","s":"fuego","r":"Causes","o":"vapor"}).to_string())["ok"], true);
        let bad_sess = eng.execute_json(&json!({"op":"assert","s":"fuego","r":"Causes","o":"hielo"}).to_string());
        assert_eq!(bad_sess["ok"], false);
        assert_eq!(bad_sess["code"], "ERR_CONTRADICTION");
    }

    #[test]
    fn test_eval_cancellation_precedence_and_ast_hints() {
        let mut eng = seeded_engine();
        // 10^12 catastrophic cancellation + 1/7
        let c = json!({"op":"eval","expr":{"t":"bin","op":"add","a":{"t":"bin","op":"sub","a":{"t":"bin","op":"mul","a":{"t":"num","v":999983},"b":{"t":"num","v":999979}},"b":{"t":"bin","op":"pow","a":{"t":"num","v":999981},"b":{"t":"num","v":2}}},"b":{"t":"bin","op":"div","a":{"t":"num","v":1},"b":{"t":"num","v":7}}}});
        let r = eng.execute_json(&c.to_string());
        assert_eq!(r["ok"], true);
        assert!((r["value"].as_f64().unwrap() - (-4.0 + 1.0 / 7.0)).abs() < 1e-12);

        // Scalar vs vault precedence for 'velocidad'
        eng.execute_json(&json!({"op":"assert","s":"velocidad","r":"value","o":9.81}).to_string());
        let r_mul = eng.execute_json(&json!({"op":"eval","expr":{"t":"bin","op":"mul","a":{"t":"var","name":"velocidad"},"b":{"t":"num","v":2}}}).to_string());
        assert!((r_mul["value"].as_f64().unwrap() - 19.62).abs() < 1e-9);
        let r_dot = eng.execute_json(&json!({"op":"eval","expr":{"t":"bin","op":"dot","a":{"t":"un","op":"neg","a":{"t":"var","name":"velocidad"}},"b":{"t":"var","name":"velocidad"}}}).to_string());
        assert!((r_dot["value"].as_f64().unwrap() + 1.0).abs() < 1e-6);

        // Smart "un" vs "bin" hint
        let bad_un = eng.execute_json(&json!({"op":"eval","expr":{"t":"un","op":"pow","a":{"t":"num","v":2},"b":{"t":"num","v":3}}}).to_string());
        assert_eq!(bad_un["ok"], false);
        assert!(bad_un["error"].as_str().unwrap().contains("\"bin\""));
    }

    #[test]
    fn test_mcp_jsonrpc_roundtrip() {
        let mut eng = seeded_engine();
        let init = handle_rpc_request(&mut eng, &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})).unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "cgrm-rs");

        let list = handle_rpc_request(&mut eng, &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"})).unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 4);

        let call = handle_rpc_request(&mut eng, &json!({
            "jsonrpc":"2.0","id":3,"method":"tools/call",
            "params":{"name":"cgrm_eval","arguments":{"expr":{"t":"bin","op":"mul","a":{"t":"num","v":12},"b":{"t":"num","v":34}}}}
        })).unwrap();
        let txt = call["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(txt).unwrap();
        assert_eq!(parsed["value"], 408.0);
    }

    #[test]
    fn test_dual_error_theory_pendulum_and_cancellation() {
        let mut eng = CgrmEngine::new(CgrmModel::new(32));
        eng.execute_json(&json!({"op":"assert","s":"l","r":"value","o":1.0,"err":0.002}).to_string());
        eng.execute_json(&json!({"op":"assert","s":"g","r":"value","o":9.81,"err":0.01}).to_string());
        let r = eng.execute_json(&json!({
            "op":"eval",
            "code":"2 * 3.141592653589793 * sqrt(l / g)",
            "trace": true
        }).to_string());
        assert_eq!(r["ok"], true);
        assert_eq!(r["kind"], "dual");
        let t_exact = 2.0 * std::f64::consts::PI * (1.0f64 / 9.81).sqrt();
        let rss_exact = t_exact * ((0.002 / 2.0f64).powi(2) + (0.01 / (2.0 * 9.81f64)).powi(2)).sqrt();
        assert!((r["value"].as_f64().unwrap() - t_exact).abs() < 1e-13);
        assert!((r["err_rss"].as_f64().unwrap() - rss_exact).abs() < 1e-13);
        assert!(r["trace"].as_array().unwrap().len() >= 3);

        // Correlated cancellation x - x == 0 +/- 0
        eng.execute_json(&json!({"op":"assert","s":"x","r":"value","o":10.0,"err":0.5}).to_string());
        let rc = eng.execute_json(&json!({"op":"eval","code":"x - x"}).to_string());
        assert_eq!(rc["value"].as_f64().unwrap(), 0.0);
        assert_eq!(rc["err_rss"].as_f64().unwrap(), 0.0);
    }

    #[test]
    fn test_compact_dsl_full_64_round_sha256_abc() {
        let mut eng = CgrmEngine::new(CgrmModel::new(32));
        let h0: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let k64: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut w = [0u32; 64];
        w[0] = 0x61626380;
        w[15] = 24;
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        for (reg, &val) in ["a", "b", "c", "d", "e", "f", "g", "h"].iter().zip(h0.iter()) {
            eng.model.assert_scalar(reg, "value", val as f64, None, None, None);
        }
        for i in 0..64 {
            eng.model.assert_scalar(&format!("k{i}"), "value", k64[i] as f64, None, None, None);
            eng.model.assert_scalar(&format!("w{i}"), "value", w[i] as f64, None, None, None);
        }
        let code = "s1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25); ch = (e & f) ^ (~e & g); t1 = add_mod32(h, s1, ch, k[i], w[i]); s0 = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22); maj = (a & b) ^ (a & c) ^ (b & c); t2 = add_mod32(s0, maj); h = g; g = f; f = e; e = add_mod32(d, t1); d = c; c = b; b = a; a = add_mod32(t1, t2)";
        let r = eng.execute_json(&json!({"op":"eval","repeat":64,"code":code}).to_string());
        assert_eq!(r["ok"], true);
        assert_eq!(r["iterations"], 64);

        let mut digest = String::new();
        for (idx, reg) in ["a", "b", "c", "d", "e", "f", "g", "h"].iter().enumerate() {
            let v = eng.model.scalar_store[*reg].1 as u32;
            digest.push_str(&format!("{:08x}", h0[idx].wrapping_add(v)));
        }
        assert_eq!(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn test_science_si_codata_periodic_solvers() {
        let mut eng = CgrmEngine::new(CgrmModel::new(16));

        // 1. Pendulum SI unit conversion (cm -> m) + Dual error theory
        let r1 = eng.execute_json(&json!({"op":"assert","s":"L","r":"len","o":145.0,"err":0.4,"unit":"cm"}).to_string());
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["unit"], "m");
        assert!((r1["value"].as_f64().unwrap() - 1.45).abs() < 1e-12);

        let r2 = eng.execute_json(&json!({"op":"assert","s":"g","r":"acc","o":9.80665,"err":0.005,"unit":"m/s^2"}).to_string());
        assert_eq!(r2["ok"], true);
        let rt = eng.execute_json(&json!({"op":"eval","code":"2 * pi * sqrt(L / g)"}).to_string());
        assert_eq!(rt["ok"], true);
        assert_eq!(rt["kind"], "dual");
        assert_eq!(rt["unit"], "s");
        assert!((rt["value"].as_f64().unwrap() - 2.0 * std::f64::consts::PI * (1.45_f64 / 9.80665).sqrt()).abs() < 1e-12);

        // 2. Dimension mismatch & physical bound guardrails
        let bad = eng.execute_json(&json!({"op":"eval","code":"L + g"}).to_string());
        assert_eq!(bad["ok"], false);
        assert_eq!(bad["code"], "ERR_DIMENSION_MISMATCH");

        let cold = eng.execute_json(&json!({"op":"assert","s":"Tbad","r":"temp","o":-280.0,"unit":"degC"}).to_string());
        assert_eq!(cold["ok"], false);
        assert_eq!(cold["code"], "ERR_PHYSICAL_BOUND");

        // 3. CODATA + Periodic table: N2 RMS speed at 25 degC -> m/s
        eng.execute_json(&json!({"op":"assert","s":"T","r":"temp","o":25.0,"unit":"degC"}).to_string());
        let rv = eng.execute_json(&json!({"op":"eval","code":"sqrt(3 * R_gas * T / molar_mass(N2))"}).to_string());
        assert_eq!(rv["ok"], true);
        assert_eq!(rv["unit"], "m/s");
        let exp_v = (3.0_f64 * 8.31446261815324 * 298.15 / (2.0 * 14.007e-3)).sqrt();
        assert!((rv["value"].as_f64().unwrap() - exp_v).abs() < 1e-10);

        // 4. Dual Newton-Raphson Kepler solver & Gauss-Legendre Gaussian integral
        let rsol = eng.execute_json(&json!({"op":"eval","code":"solve(x - 0.2 * sin(x) - 1.0, x, 1.0)"}).to_string());
        assert_eq!(rsol["ok"], true);
        let root = rsol["value"].as_f64().unwrap();
        assert!((root - 0.2 * root.sin() - 1.0).abs() < 1e-13);

        let rint = eng.execute_json(&json!({"op":"eval","code":"integrate(exp(-(x ** 2)), x, 0, 1)"}).to_string());
        assert_eq!(rint["ok"], true);
        assert!((rint["value"].as_f64().unwrap() - 0.7468241328124271).abs() < 1e-13);
    }
}
