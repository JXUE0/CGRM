mod engine;
mod mcp;
mod model;
mod schema;

use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::json;

use crate::engine::CgrmEngine;
use crate::model::CgrmModel;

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

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("mcp");

    let weights_dir = env::var("CGRM_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    match mode {
        "mcp" => {
            let (model, load_ms) = load_model_from_dir(&weights_dir);
            eprintln!(
                "[cgrm-rs] MCP stdio ready (loaded vault={} rotors={} in {:.1} ms)",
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
                eprintln!("Usage: cgrm exec '<json-command>'");
                std::process::exit(2);
            };
            let (model, _) = load_model_from_dir(&weights_dir);
            let mut eng = CgrmEngine::new(model);
            println!("{}", eng.execute_json(raw));
        }
        "bench" => run_bench(&weights_dir),
        _ => {
            eprintln!("Usage: cgrm [mcp | exec '<json>' | bench]");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::handle_rpc_request;
    use crate::schema::strip_accents;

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
}
