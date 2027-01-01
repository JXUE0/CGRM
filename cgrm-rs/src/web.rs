//! The engine as a WebAssembly module, used by the website's Worker (`worker/engine.js`).
//!
//! It runs the same `execute_json` as `cgrm exec` and the MCP server. The caller writes a UTF-8 command
//! into the buffer from `cgrm_input`, calls `cgrm_execute`, and reads that many bytes at `cgrm_output`.
//! Memory lives as long as the module instance, so the Worker makes a new instance for each visitor.

use std::cell::RefCell;

use serde_json::json;

use crate::engine::CgrmEngine;
use crate::guide;
use crate::model::CgrmModel;

/// Work allowed to one visitor's question: enough for a double integral, and one or two seconds in the worst case.
const MAX_STEPS: u64 = 4_000_000;

thread_local! {
    static ENGINE: RefCell<CgrmEngine> = RefCell::new({
        let mut engine = CgrmEngine::new(CgrmModel::new(128));
        engine.limit_steps(MAX_STEPS);
        engine
    });
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn input() -> String {
    INPUT.with_borrow(|bytes| String::from_utf8_lossy(bytes).into_owned())
}

fn reply(text: String) -> usize {
    OUTPUT.with_borrow_mut(|out| {
        *out = text;
        out.len()
    })
}

/// Make room for `len` bytes of input and return where to write it.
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
    let command = input();
    reply(ENGINE.with_borrow_mut(|engine| engine.execute_json(&command)).to_string())
}

/// Take a question from the input buffer and describe what the engine accepts for it, for the instructions
/// of the language model.
#[no_mangle]
pub extern "C" fn cgrm_guide() -> usize {
    let mut out = json!({ "commands": guide::COMMANDS, "example": guide::EXAMPLE });
    if guide::needs_data_tools(&input()) {
        out["data_commands"] = json!(guide::DATA_COMMANDS);
        out["data_example"] = json!(guide::DATA_EXAMPLE);
    }
    if let Some(laws) = guide::laws_for(&input()) {
        out["laws"] = json!(laws);
        out["law_example"] = json!(guide::LAW_EXAMPLE);
    }
    reply(out.to_string())
}

/// Where the last result starts.
#[no_mangle]
pub extern "C" fn cgrm_output() -> *const u8 {
    OUTPUT.with_borrow(|out| out.as_ptr())
}
