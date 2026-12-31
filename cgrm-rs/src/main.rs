use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::json;

use cgrm::engine::CgrmEngine;
use cgrm::mcp;
use cgrm::model::CgrmModel;
use cgrm::proxy;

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

fn run_bench(dir: &Path) {
    let (model, load_ms) = load_model_from_dir(dir);
    let mut eng = CgrmEngine::new(model);

    println!("========================================================================");
    println!("  CGRM-RS (NATIVE RUST f64) BENCHMARK — 43,954-NODE VAULT");
    println!("========================================================================");
    println!(
        "Load time: {:.2} ms | vault={} | rotors={} | dim={}\n",
        load_ms,
        eng.model.vocab.len(),
        eng.model.rotors.len(),
        eng.model.dim
    );

    // 1. Exact f64 AST arithmetic + 10^12 catastrophic cancellation
    let cases = [
        (
            "(450 * 12) + 89",
            json!({"op":"eval","expr":{"t":"bin","op":"add","a":{"t":"bin","op":"mul","a":{"t":"num","v":450},"b":{"t":"num","v":12}},"b":{"t":"num","v":89}}}),
            5489.0,
        ),
        (
            "2^32 - 1",
            json!({"op":"eval","expr":{"t":"bin","op":"sub","a":{"t":"bin","op":"pow","a":{"t":"num","v":2},"b":{"t":"num","v":32}},"b":{"t":"num","v":1}}}),
            4294967295.0,
        ),
        (
            "(999983*999979 - 999981^2) + 1/7",
            json!({"op":"eval","expr":{"t":"bin","op":"add","a":{"t":"bin","op":"sub","a":{"t":"bin","op":"mul","a":{"t":"num","v":999983},"b":{"t":"num","v":999979}},"b":{"t":"bin","op":"pow","a":{"t":"num","v":999981},"b":{"t":"num","v":2}}},"b":{"t":"bin","op":"div","a":{"t":"num","v":1},"b":{"t":"num","v":7}}}}),
            -4.0 + 1.0 / 7.0,
        ),
    ];
    println!("--- 1. EXACT FLOAT64 AST ARITHMETIC ---");
    for (lbl, cmd, expected) in cases {
        let r = eng.execute_json(&cmd.to_string());
        let val = r["value"].as_f64().unwrap();
        println!(
            "  {:<34} = {:>18.6} | abs_err={:.2e} | {:.4} ms",
            lbl,
            val,
            (val - expected).abs(),
            r["latency_ms"].as_f64().unwrap()
        );
    }

    // 2. 20-fact Sherman-Morrison RLS recall + Boros replay verify
    let pairs = [
        ("agua", "vapor"),
        ("fuego", "ceniza"),
        ("hielo", "frío"),
        ("sol", "calor"),
        ("viento", "erosión"),
        ("lluvia", "inundación"),
        ("oxígeno", "combustión"),
        ("electricidad", "luz"),
        ("gravedad", "caída"),
        ("tiempo", "envejecimiento"),
        ("semilla", "árbol"),
        ("nube", "tormenta"),
        ("hambre", "debilidad"),
        ("música", "alegría"),
        ("veneno", "muerte"),
        ("estudio", "conocimiento"),
        ("fricción", "calor"),
        ("presión", "explosión"),
        ("corrosión", "óxido"),
        ("vacuna", "inmunidad"),
    ];

    println!("\n--- 2. SHERMAN-MORRISON RLS (20 SPANISH FACTS) + BOROS REPLAY ---");
    let t_ins = Instant::now();
    for (s, o) in pairs {
        eng.execute_json(&json!({"op":"assert","s":s,"r":"Causes","o":o}).to_string());
    }
    let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;

    let mut hits = 0usize;
    let mut sim_sum = 0.0f64;
    let mut q_ms_sum = 0.0f64;
    for (s, o) in pairs {
        let tq = Instant::now();
        let rec = eng.model.recall_64(s, "Causes", 1);
        q_ms_sum += tq.elapsed().as_secs_f64() * 1000.0;
        let target = eng.model.resolve_word(o).unwrap_or_else(|| o.to_string());
        if let Some((w, sim)) = rec.first() {
            if *w == target {
                hits += 1;
                sim_sum += *sim;
            }
        }
    }
    let avg_q = q_ms_sum / pairs.len() as f64;
    let avg_cos = if hits > 0 { sim_sum / hits as f64 } else { 0.0 };
    println!(
        "  Recall: {}/20 (avg_cos={:.4}) | insert_20={:.3} ms | avg_recall={:.3} ms",
        hits, avg_cos, ins_ms, avg_q
    );

    let rep = eng.execute_json(&json!({"op":"state","action":"verify"}).to_string());
    println!(
        "  Boros verify_replay: verified={} | steps={} | sha256={}... | {:.3} ms",
        rep["verified"],
        rep["replay_steps"],
        &rep["state_sha256"].as_str().unwrap()[..16],
        rep["latency_ms"].as_f64().unwrap()
    );

    // 3. Clifford geometry
    println!("\n--- 3. CLIFFORD GEOMETRY Cl(128,0) ---");
    for op in ["dot", "wedge", "geo"] {
        let cmd = json!({"op":"eval","expr":{"t":"bin","op":op,"a":{"t":"var","name":"agua"},"b":{"t":"var","name":"fuego"}}});
        let r = eng.execute_json(&cmd.to_string());
        println!(
            "  {:5}(agua, fuego) -> {} ({:.4} ms)",
            op,
            r["value"],
            r["latency_ms"].as_f64().unwrap()
        );
    }

    let cl = eng.execute_json(&json!({"op":"state","action":"clear"}).to_string());
    println!(
        "\nSession clear: ok={} ({:.4} ms)",
        cl["ok"],
        cl["latency_ms"].as_f64().unwrap()
    );
}

/// Whether the program was opened from inside a ZIP, which leaves it in a folder that is soon deleted.
///
/// File Explorer, WinRAR and 7-Zip extract the file that is opened to the temporary folder.
fn in_temporary_folder() -> bool {
    let real = |path: PathBuf| path.canonicalize().ok(); // the same folder can have a short name, as in `JOHNSM~1`
    match (env::current_exe().ok().and_then(real), real(env::temp_dir())) {
        (Some(exe), Some(temp)) => cfg!(windows) && exe.starts_with(temp),
        _ => false,
    }
}

fn print_mcp_init(client: &str) {
    let exe = env::current_exe()
        .ok()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "cgrm.exe".to_string());
    let data_dir = env::current_dir()
        .ok()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| ".".to_string());
    let snippet = json!({
        "mcpServers": {
            "cgrm": {
                "command": exe,
                "args": ["mcp"],
                "env": { "CGRM_DATA_DIR": data_dir }
            }
        }
    });
    println!("# CGRM v{} MCP configuration ({client})", env!("CARGO_PKG_VERSION"));
    println!("# Paste into your {client} MCP config file:");
    println!("{}", serde_json::to_string_pretty(&snippet).unwrap());
    if in_temporary_folder() {
        eprintln!();
        eprintln!("WARNING: do not use this configuration. cgrm.exe is in a temporary folder that will be deleted.");
        eprintln!("Extract the ZIP to a folder that stays, such as Documents\\CGRM, and run `cgrm init` from there.");
    }
}

fn print_usage() {
    println!("CGRM v{} — Deterministic IEEE-754 float64 Scientific Verifier", env!("CARGO_PKG_VERSION"));
    println!("Usage:");
    println!("  cgrm exec '<json-command-or-array>'");
    println!("  cgrm proxy [--upstream http://127.0.0.1:1337/v1] [--port 8765] [--always-active]");
    println!("  cgrm mcp");
    println!("  cgrm init [claude|cursor|opencode|atomic]");
    println!("  cgrm bench");
    println!("Desktop UI: use the standalone pure-Rust CGRM-Lab studio (https://github.com/Xue-Studios/CGRM-Lab).");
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
    if in_temporary_folder() {
        println!("CGRM v{} works, but first extract it from the ZIP.", env!("CARGO_PKG_VERSION"));
        println!("It is now in a temporary folder, which is deleted when you close the ZIP.");
        println!();
        println!("  1. Extract all the files of the ZIP to a folder that stays, such as Documents\\CGRM.");
        println!("  2. Open cgrm.exe from that folder. It then shows how to use it.");
    } else {
        explain_use();
    }
    println!();
    println!("Press Enter to close this window.");
    let _ = std::io::stdin().read_line(&mut String::new());
}

fn explain_use() {
    let exe = env::current_exe().unwrap_or_else(|_| PathBuf::from("cgrm.exe"));
    let folder = exe.parent().unwrap_or(Path::new(".")).display();
    println!("CGRM v{} works, but it has no window of its own.", env!("CARGO_PKG_VERSION"));
    println!("You use it from a terminal, or your AI agent uses it for you.");
    println!();
    println!("To try it, press the Windows key, type cmd, press Enter and paste these two lines:");
    println!();
    println!("  cd /d \"{folder}\"");
    println!("  cgrm exec \"{{\\\"op\\\":\\\"eval\\\",\\\"code\\\":\\\"1234 * 5678\\\"}}\"");
    println!();
    println!("To connect it to your agent, run this there and paste what it prints in the agent's MCP settings:");
    println!();
    println!("  cgrm init claude     (or cursor, opencode, atomic)");
    println!();
    println!("For a program with windows and buttons, get CGRM-Lab:");
    println!("  https://github.com/Xue-Studios/CGRM-Lab");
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
        "init" => {
            let client = args.get(2).map(|s| s.as_str()).unwrap_or("claude / cursor / opencode / atomic");
            print_mcp_init(client);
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
        "proxy" => {
            let mut upstream = env::var("CGRM_UPSTREAM")
                .unwrap_or_else(|_| "http://127.0.0.1:1337/v1".to_string());
            let mut port: u16 = env::var("CGRM_PROXY_PORT")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8765);
            let mut always_active = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--upstream" if i + 1 < args.len() => {
                        upstream = args[i + 1].clone();
                        i += 2;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8765);
                        i += 2;
                    }
                    "--always-active" => {
                        always_active = true;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            let cfg = proxy::ProxyConfig {
                upstream,
                port,
                always_active,
            };
            if let Err(e) = proxy::run_proxy_server(cfg) {
                eprintln!("[cgrm-rs] proxy error: {e}");
                std::process::exit(1);
            }
        }
        "bench" => run_bench(&weights_dir),
        _ => {
            print_usage();
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cgrm::mcp::handle_rpc_request;
    use cgrm::schema::strip_accents;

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

    #[test]
    fn test_backpack_router_and_tag_interception() {
        use crate::proxy::{execute_cgrm_blocks, extract_cgrm_blocks, needs_cgrm_backpack};

        // Passive fast-path: normal chat should NOT activate the backpack
        assert!(!needs_cgrm_backpack("Hello, how are you?"));
        assert!(!needs_cgrm_backpack("Write a short email thanking my colleague."));
        assert!(!needs_cgrm_backpack("Who was Isaac Newton?"));

        // Active backpack path: scientific / math / unit prompts
        assert!(needs_cgrm_backpack("Pendulum L = 145 +/- 0.4 cm, find period T."));
        assert!(needs_cgrm_backpack("Compute the molar mass of Ca(OH)2 and RMS speed at 25 degC."));
        assert!(needs_cgrm_backpack("Solve x - 0.2*sin(x) - 1 = 0"));
        assert!(needs_cgrm_backpack("What is 999983 * 999979 - 999981^2?"));

        // Tag extraction + in-memory execution
        let llm_out = "Let me verify this in CGRM:\n<cgrm>[{\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"},{\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}]</cgrm>";
        let blocks = extract_cgrm_blocks(llm_out);
        assert_eq!(blocks.len(), 1);
        let mut eng = CgrmEngine::new(CgrmModel::new(16));
        let (results, _ms) = execute_cgrm_blocks(&mut eng, &blocks);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["unit"], "m");
        assert_eq!(results[1]["ok"], true);
        assert_eq!(results[1]["unit"], "s");
    }
}
