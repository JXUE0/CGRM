//! The engine as a WebAssembly module, used by the website's Worker (`worker/engine.js`).
//!
//! It runs the same `execute_json` as `cgrm exec` and the MCP server. The caller writes a UTF-8 command
//! into the buffer from `cgrm_input`, calls `cgrm_execute`, and reads that many bytes at `cgrm_output`.
//! Memory lives as long as the module instance, so the Worker makes a new instance for each visitor.

use std::cell::RefCell;

use serde_json::json;

use crate::engine::CgrmEngine;
use crate::model::CgrmModel;
use crate::{dsl, mcp, science};

/// Work allowed to one visitor's question. A single smooth integral takes a few thousand steps.
const MAX_STEPS: u64 = 500_000;

thread_local! {
    static ENGINE: RefCell<CgrmEngine> = RefCell::new({
        let mut engine = CgrmEngine::new(CgrmModel::new(128));
        engine.limit_steps(MAX_STEPS);
        engine
    });
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn reply(text: String) -> usize {
    OUTPUT.with_borrow_mut(|out| {
        *out = text;
        out.len()
    })
}

/// Make room for a command of `len` bytes and return where to write it.
#[no_mangle]
pub extern "C" fn cgrm_input(len: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|input| {
        input.clear();
        input.resize(len, 0);
        input.as_mut_ptr()
    })
}

/// Run the command in the input buffer and return the length of its JSON result.
#[no_mangle]
pub extern "C" fn cgrm_execute() -> usize {
    let command = INPUT.with_borrow(|input| String::from_utf8_lossy(input).into_owned());
    reply(ENGINE.with_borrow_mut(|engine| engine.execute_json(&command)).to_string())
}

/// Describe what this engine accepts, for the instructions that the language model gets.
#[no_mangle]
pub extern "C" fn cgrm_guide() -> usize {
    let describe = |tool: &str| {
        mcp::tools_schema()
            .as_array()
            .and_then(|tools| tools.iter().find(|t| t["name"] == tool))
            .map(|t| t["description"].clone())
    };
    let guide = json!({
        "assert": describe("cgrm_assert"),
        "eval": describe("cgrm_eval"),
        "functions": dsl::function_names(),
        "constants": science::CODATA_NAMES,
    });
    reply(guide.to_string())
}

/// Where the last result starts.
#[no_mangle]
pub extern "C" fn cgrm_output() -> *const u8 {
    OUTPUT.with_borrow(|out| out.as_ptr())
}
