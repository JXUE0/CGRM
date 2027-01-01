//! The library of known laws in the native core: the same laws, answers and words as the Python package.
//!
//! The worked examples of `tests/laws_cases.json` run in `data.rs`. `tests/test_laws.py` also checks every line of a law.

use cgrm::engine::CgrmEngine;
use cgrm::guide::{laws_for, LAW_COMMANDS, LAW_EXAMPLE};
use cgrm::laws::{for_question, library, search, MAX_FOUND};
use cgrm::model::CgrmModel;
use serde_json::{json, Value};

const QUESTIONS: &str = include_str!("../../tests/laws_questions.json");

fn run(eng: &mut CgrmEngine, cmd: Value) -> Value {
    let res = eng.execute_json(&cmd.to_string());
    assert_eq!(res["ok"], true, "{cmd}: {res}");
    res
}

fn calc(eng: &mut CgrmEngine, code: &str) -> Value {
    run(eng, json!({"op": "eval", "code": code}))
}

#[test]
fn both_copies_are_equal() {
    assert_eq!(include_str!("../src/laws.json"), include_str!("../../src/cgrm/laws.json"));
}

#[test]
fn every_symbol_comes_back() {
    for law in library() {
        let mut eng = CgrmEngine::new(CgrmModel::new(16));
        for (i, sym) in law.symbols.iter().enumerate().skip(1) {
            let value = match (sym.s.as_str(), sym.unit.as_str()) {
                ("h", _) => 6.62607015e-34,
                ("a2" | "eff", _) => 0.3,
                ("Th", _) => 410.0,
                (_, "rad") => 0.4,
                (_, "J/mol") => 5000.0,
                (_, "J") if law.name == "photoelectric" => 2e-19,
                (_, "K") => 290.0,
                (_, "Hz") => 9e14,
                _ => 1.3 + 0.7 * i as f64,
            };
            let mut cmd = json!({"op": "assert", "s": format!("my_{}", sym.s), "r": "v", "o": value});
            if !matches!(sym.unit.as_str(), "1" | "any") {
                cmd["unit"] = json!(sym.unit);
            }
            run(&mut eng, cmd);
        }
        let first = &law.symbols[0].s;
        for (i, sym) in law.symbols.iter().enumerate() {
            let others: Vec<String> =
                law.symbols.iter().filter(|other| other.s != sym.s).map(|other| format!("{0}=my_{0}", other.s)).collect();
            let call = format!("law({}, {}, {})", law.name, sym.s, others.join(", "));
            if i == 0 {
                calc(&mut eng, &format!("my_{first} = {call}"));
            }
            let res = calc(&mut eng, &format!("{call} / my_{}", sym.s));
            assert!((res["value"].as_f64().unwrap() - 1.0).abs() < 1e-9 && res.get("unit").is_none(), "{call}: {res}");
            assert!(res["notes"].to_string().contains(&format!("{}: {} = ", law.name, sym.s)), "{call}: {res}");
        }
    }
}

#[test]
fn a_question_finds_its_law() {
    let questions: Value = serde_json::from_str(QUESTIONS).unwrap();
    for case in questions.as_array().unwrap() {
        let question = case["question"].as_str().unwrap();
        let found: Vec<&str> = search(question).iter().map(|law| law.name.as_str()).collect();
        let wanted: Vec<&str> = case["laws"].as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect();
        assert!(found.starts_with(&wanted) && found.is_empty() == wanted.is_empty(), "{question}: {found:?}");
        assert_eq!(laws_for(question).is_some(), !wanted.is_empty());
    }
}

#[test]
fn the_text_for_a_model_does_not_grow() {
    let everything: Vec<&str> = library().iter().flat_map(|law| &law.about).map(|word| word.as_str()).collect();
    assert_eq!(for_question(&everything.join(" "), true).lines().count(), MAX_FOUND);
    // The same words as the Python package
    assert_eq!(
        for_question("How long is the swing of a pendulum?", true),
        "- pendulum: T = 2*pi*sqrt(L/g), with T period of one full swing (s); L length (m); g gravity (m/s^2). \
         Small swings, under about 15 deg, of a small weight on a light string, not of a rod or a plate. \
         From a line: f = fit_line(L, T**2); law(pendulum, g, f)."
    );
    let asked = laws_for("How long is the swing of a pendulum?").unwrap();
    assert!(asked.starts_with(LAW_COMMANDS) && !asked.contains("fit_line"), "{asked}");
    let with_data = laws_for("A pendulum: L = 0.4, 0.5, 0.6, 0.7 m. Fit a line to T**2 against L.").unwrap();
    assert!(with_data.contains("give the fit to the law"), "{with_data}");
}

#[test]
fn the_example_of_the_guide_works() {
    let mut eng = CgrmEngine::new(CgrmModel::new(16));
    let commands: Value = serde_json::from_str(LAW_EXAMPLE).unwrap();
    let results: Vec<Value> = commands.as_array().unwrap().iter().map(|cmd| run(&mut eng, cmd.clone())).collect();
    let energy = &results[results.len() - 1];
    assert!((energy["value"].as_f64().unwrap() - 375_000.0).abs() < 1e-6 && energy["unit"] == "J", "{energy}");
}
