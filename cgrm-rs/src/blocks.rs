//! For apps that put CGRM behind a language model, as CGRM-Lab does: which questions need it, and running
//! the `<cgrm>...</cgrm>` blocks that the model writes. Nothing here opens a connection.

use serde_json::{json, Value};

use crate::clock::Instant;
use crate::engine::CgrmEngine;
use crate::guide::needs_data_tools;

/// Whether a question benefits from CGRM. It goes by words, numbers and units, without asking a model.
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
    /// Whole words after a number. Units that are also words, such as "a" or "pm", are left out.
    const UNITS: &[&str] = &[
        "v", "kv", "mv", "ma", "ua", "µa", "w", "kw", "mw", "j", "kj", "mj", "n", "kn", "uf", "µf", "nf", "pf",
        "uc", "µc", "nc", "ohm", "ohms", "kohm", "mohm", "ω", "kω", "mω", "kpa", "mpa", "bar", "khz", "mhz", "ghz",
        "mh", "uh", "µh", "mol", "mmol", "metros", "meters", "metres", "kelvin", "voltios", "volts", "amperios", "amps",
        "ohmios", "newton", "newtons", "julios", "joules", "vatios", "watts", "faradios", "farads",
    ];
    let padded = format!(" {low} ");
    if UNIT_MARKERS.iter().any(|u| padded.contains(u)) {
        return true;
    }
    let letters: Vec<char> = low.replace('μ', "µ").chars().collect();
    (1..letters.len()).filter(|i| letters[i - 1].is_ascii_digit() && !letters[*i].is_ascii_digit()).any(|i| {
        let start = if letters[i] == ' ' { i + 1 } else { i };
        let word: String = letters[start..].iter().take_while(|c| c.is_alphabetic()).collect();
        UNITS.contains(&word.as_str())
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guide::{DATA_EXAMPLE, EXAMPLE};
    use crate::model::CgrmModel;

    fn run(text: &str) -> Vec<Value> {
        execute_cgrm_blocks(&mut CgrmEngine::new(CgrmModel::new(16)), &extract_cgrm_blocks(text)).0
    }

    #[test]
    fn the_example_given_to_the_model_runs() {
        let results = run(&format!("Let me verify this:\n<cgrm>{EXAMPLE}</cgrm>"));
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r["ok"] == true), "{results:?}");
        assert_eq!(results[0]["unit"], "m");
        assert_eq!(results[1]["unit"], "s");
    }

    #[test]
    fn the_data_example_runs() {
        let results = run(&format!("<cgrm>{DATA_EXAMPLE}</cgrm>"));
        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|r| r["ok"] == true), "{results:?}");
        assert_eq!(results[2]["bound_vars"]["f_slope"]["unit"], "m/s");
        assert!(results[2]["notes"].to_string().contains("scatter"));
    }

    #[test]
    fn a_block_that_is_cut_or_fenced_still_runs_and_a_broken_one_is_an_error() {
        assert_eq!(run("<cgrm>[{\"op\":\"eval\",\"code\":\"2+2\"}]")[0]["value"], 4.0);
        assert_eq!(run("<cgrm>```json\n{\"op\":\"eval\",\"code\":\"2+2\"}\n```</cgrm>")[0]["value"], 4.0);
        assert_eq!(run("<cgrm>2+2</cgrm>")[0]["code"], "ERR_SYNTAX");
        assert!(run("No block here").is_empty());
    }

    #[test]
    fn questions_about_data_need_the_data_commands() {
        for question in [
            "Times 1, 2, 3, 4 s and distances 2.1, 3.9, 6.2, 8.0 m. What is the speed?",
            "Is the difference significant? Use a t-test.",
            "Calcula la desviación estándar de 3 y 5",
            "Fit a line to [1.5, 2.5, 3.5, 4.75]",
        ] {
            assert!(needs_cgrm_backpack(question) && needs_data_tools(question), "{question}");
        }
        for question in ["Pendulum L = 145 +/- 0.4 cm, find period T.", "What do you mean by social media?", "Add 1, 2, 3"] {
            assert!(!needs_data_tools(question), "{question}");
        }
        assert!(!needs_cgrm_backpack("What do you mean by social media?"));
    }
}
