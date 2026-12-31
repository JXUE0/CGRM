//! One backpack for a web page: its engine, and Lab's reading of the answer.
#![allow(dead_code, unused_imports)]
use std::sync::Mutex;

mod backpack;
mod media;
#[cfg(feature = "audio")]
mod audio_pack;
#[cfg(feature = "logic")]
mod logic_pack;
#[cfg(feature = "inverse")]
mod picture_pack;
#[cfg(feature = "solid")]
mod solid_pack;

use backpack::{short, Backpack, Refusal, MAX_COMMAND_BYTES};
use serde_json::{json, Value};

static INPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static OUTPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static PICTURE: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn picture() -> Vec<u8> {
    std::mem::take(&mut PICTURE.lock().unwrap())
}

/// Room for `n` bytes, which the page fills.
#[no_mangle]
pub extern "C" fn pack_input(n: usize) -> *mut u8 {
    let mut input = INPUT.lock().unwrap();
    *input = vec![0; n];
    input.as_mut_ptr()
}

/// The bytes given last are the picture of the next command.
#[no_mangle]
pub extern "C" fn pack_picture() {
    *PICTURE.lock().unwrap() = std::mem::take(&mut *INPUT.lock().unwrap());
}

fn run(text: &[u8]) -> Value {
    let refuse = |e: Refusal| {
        let mut out = json!({"ok": false, "code": "ERR_BACKPACK", "error": short(e.error)});
        if let Some(usage) = e.usage {
            out["usage"] = json!(usage);
        }
        json!({"result": out})
    };
    if text.len() > MAX_COMMAND_BYTES {
        return refuse(Refusal { error: format!("The command is longer than {} KB.", MAX_COMMAND_BYTES / 1024), usage: None });
    }
    let command: Value = match serde_json::from_slice(text) {
        Ok(c) => c,
        Err(e) => return refuse(Refusal { error: format!("This is not a command: {e}"), usage: None }),
    };
    #[cfg(feature = "logic")]
    let pack = logic_pack::LogicPack;
    #[cfg(feature = "solid")]
    let pack = solid_pack::SolidPack;
    #[cfg(feature = "audio")]
    let pack = audio_pack::AudioPack;
    #[cfg(feature = "inverse")]
    let pack = picture_pack::PicturePack;
    if !command["op"].as_str().is_some_and(|op| pack.ops().contains(&op)) {
        return refuse(Refusal { error: format!("\"op\" has to be one of: {}.", pack.ops().join(", ")), usage: None });
    }
    match pack.run(&command) {
        Ok(a) => json!({"result": a.result, "view": a.view}),
        Err(e) => refuse(e),
    }
}

/// Runs the command and says how long the answer is, in `pack_output`.
#[no_mangle]
pub extern "C" fn pack_run() -> usize {
    let text = std::mem::take(&mut *INPUT.lock().unwrap());
    let answer = run(&text).to_string().into_bytes();
    let mut out = OUTPUT.lock().unwrap();
    *out = answer;
    out.len()
}

/// Puts a sound or a file of the last answer in `pack_output`, by the id that the answer gives.
#[no_mangle]
pub extern "C" fn pack_media() -> usize {
    let id = String::from_utf8(std::mem::take(&mut *INPUT.lock().unwrap())).unwrap_or_default();
    let mut out = OUTPUT.lock().unwrap();
    *out = media::get(&id).map(|b| b.to_vec()).unwrap_or_default();
    out.len()
}

#[no_mangle]
pub extern "C" fn pack_output() -> *const u8 {
    OUTPUT.lock().unwrap().as_ptr()
}
