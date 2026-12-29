# CGRM-Lab Pure-Rust Exact-Science Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Purify `JXUE0/CGRM` (`cgrm-rs`) into a clean headless engine/crate (removing embedded HTML UI) and build `JXUE0/CGRM-Lab`, a standalone 100% pure-Rust (`egui`/`eframe`) multi-turn scientific chat & backpack studio connecting to any OpenAI-compatible LLM with toggleable `CGRM-Sci` + `CGRM-Canvas` coprocessors, honest token telemetry, inline deterministic GPU rendering, rich unbreakable theory/math/schematic formatting, A/B comparison, and an optional `127.0.0.1` loopback proxy.

**Architecture:** Phase 1 strips `ui.html` from `JXUE0/CGRM`, exposes `cgrm-rs/src/lib.rs`, and pushes to `origin/main`. Phase 2 creates `C:\Users\Jxue\Documents\CGRM-Lab` linking `cgrm` in-process alongside a pure-Rust `rayon`-parallel `float64` `CGRM-Canvas` engine behind a modular `Coprocessor` trait, driven by an SSE-streaming background orchestrator, an unbreakable scientific block formatter, a stoppable loopback proxy, and a 3-pane dark `egui` desktop UI.

**Tech Stack:** Rust 2021 (`rustc 1.100.1`, Windows MSVC), `eframe` / `egui` (`glow`), `cgrm` (crate), `rayon`, `png`, `sha2`, `ureq`, `serde` / `serde_json`, `rfd`.

**Spec:** [2026-12-29-cgrm-lab-rust-studio-design.md](file:///c:/Users/Jxue/Documents/CGRM/docs/superpowers/specs/2026-12-29-cgrm-lab-rust-studio-design.md)

## Global Constraints

- **Pure Rust, single binary:** Zero browser/WebView, zero Python runtime, zero Tokio async bloat (`ureq` + `std::thread` + `mpsc`). Release profile (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `strip = true`).
- **Public English copy:** All code, comments, UI labels, presets, READMEs, and tests are in technical English.
- **Zero `eval()` / zero shell execution:** Both `cgrm` DSL and `canvas_dsl` parse into bounded ASTs (`max_tokens = 700`, `max_depth = 28`, `max_stmts = 48`).
- **Loopback-only proxy:** Optional local proxy binds strictly to `127.0.0.1:<port>` with loopback-only CORS and strict route allowlist.
- **Honest telemetry:** Never report token savings when `cgrm_used == false`; always accumulate `prompt_tokens + completion_tokens = total_tokens` across all backpack rounds; mark estimated token counts with `~`.
- **Credential safety:** Mask API keys in UI; never persist API key to disk unless opt-in `remember_api_key` is explicitly `true` (default `false`).
- **Non-blocking UI:** Every HTTP call, multi-round backpack run, A/B compare, and 1080p/4K PNG export runs on a worker thread so the `egui` render loop stays responsive.

## Review Focus

1. **Truncated or malformed `<cgrm>` JSON from an LLM (e.g. hitting `max_tokens`):** Must NOT silently report `PASSIVE · Bypassed`; must surface a clear `parse_error` while preserving raw compiler text for audit (pinned in Task 5).
2. **Upstream OpenAI server rejecting `stream_options: {"include_usage": true}` or omitting `usage` completely (common on Ollama / llama.cpp / Foundry Local):** Must fall back cleanly without failing the turn and mark estimated token counts with `estimated: true` (pinned in Task 4).
3. **Malformed Markdown, unclosed code fences, raw LaTeX, or huge unbroken strings inside theory/schematic replies:** Must render cleanly in `egui` without panicking, swallowing text, or breaking column widths (pinned in Task 6).
4. **Canvas shader dividing by zero, producing `NaN`/`Inf`, or exceeding depth/statement limits:** Must sanitize non-finite pixels to `[0, 1]` or reject oversized ASTs safely without crashing the render thread (pinned in Task 2).
5. **External proxy client sending a dummy `Authorization: Bearer sk-local` header while `CGRM-Lab` has a real upstream API key configured, or stopping/restarting the proxy port:** Must use `CGRM-Lab`'s configured upstream key and cleanly release the TCP listener on stop (pinned in Task 7).

---

### Task 1: Purify `JXUE0/CGRM` (`cgrm-rs` crate export & remove embedded HTML UI)

**Files:**
- Delete: `C:\Users\Jxue\Documents\CGRM\cgrm-rs\src\ui.html`
- Create: `C:\Users\Jxue\Documents\CGRM\cgrm-rs\src\lib.rs`
- Modify: `C:\Users\Jxue\Documents\CGRM\cgrm-rs\Cargo.toml`
- Modify: `C:\Users\Jxue\Documents\CGRM\cgrm-rs\src\proxy.rs:15-25,340-375`
- Modify: `C:\Users\Jxue\Documents\CGRM\cgrm-rs\src\main.rs:1-15,180-290`
- Modify: `C:\Users\Jxue\Documents\CGRM\README.md` (note `cgrm` is now headless engine + crate; GUI lives in `CGRM-Lab`)

**Interfaces:**
- Produces: Rust library crate `cgrm` exposing `pub mod dsl; pub mod dual; pub mod engine; pub mod model; pub mod proxy; pub mod schema; pub mod science;`.
- Produces: Headless `cgrm` CLI where no-arg prints usage help and exits `0`, and `GET /` on `cgrm proxy` returns JSON health/status instead of HTML.

- [ ] **Step 1: Add unit test asserting `cgrm::proxy::needs_cgrm_backpack` and `cgrm::engine::CgrmEngine` work via library crate**

Add a doc/integration test `cgrm-rs/tests/crate_api.rs`:
```rust
use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use cgrm::proxy::needs_cgrm_backpack;

#[test]
fn crate_exports_engine_and_router() {
    assert!(needs_cgrm_backpack("Pendulum L = 145 +/- 0.4 cm"));
    assert!(!needs_cgrm_backpack("Hello, how are you?"));
    let mut eng = CgrmEngine::new(CgrmModel::new(16));
    let res = eng.execute_json(r#"{"op":"eval","code":"2 + 2"}"#);
    assert_eq!(res["ok"], true);
    assert_eq!(res["value"].as_f64().unwrap(), 4.0);
}
```

- [ ] **Step 2: Run test to verify it fails before `lib.rs` exists**

Run: `cargo test --manifest-path cgrm-rs/Cargo.toml --test crate_api`
Expected: FAIL because `cgrm` has no `[lib]` target yet.

- [ ] **Step 3: Expose `cgrm-rs/src/lib.rs`, update `Cargo.toml`, remove `ui.html` and `ui` mode**

- Add `[lib]` (`name = "cgrm"`, `path = "src/lib.rs"`) in `cgrm-rs/Cargo.toml`.
- Create `cgrm-rs/src/lib.rs` declaring `pub mod dsl; pub mod dual; pub mod engine; pub mod model; pub mod proxy; pub mod schema; pub mod science;`.
- Delete `cgrm-rs/src/ui.html`.
- In `cgrm-rs/src/proxy.rs`: remove `const UI_HTML`, remove `("GET", "/ui")` from allowlist, return JSON status (`{"ok":true,"service":"cgrm-backpack-proxy","mode":"headless",...}`) on `GET /` and `GET /health`.
- In `cgrm-rs/src/main.rs`: import modules from `cgrm::*` (keeping `mod mcp;` local to binary), remove `"ui"` mode and OS browser launch code, make no-arg invocation print concise CLI help (`cgrm <mcp|exec|proxy|bench|init>`) and exit `0`.
- Update `README.md` to reflect pure headless `cgrm` CLI/MCP/proxy + crate (`v1.2.1` or `main`).

- [ ] **Step 4: Run full test suite and CLI smoke test**

Run: `cargo test --manifest-path cgrm-rs/Cargo.toml; cargo run --manifest-path cgrm-rs/Cargo.toml`
Expected: All unit tests + `crate_api` PASS; no-arg `cgrm` prints usage and exits `0`.

- [ ] **Step 5: Commit and push `JXUE0/CGRM` `main`**

```powershell
git add -A cgrm-rs README.md
git commit -m "refactor(cgrm-rs): remove embedded HTML UI and expose cgrm as a pure Rust library crate"
git push origin main
```

---

### Task 2: Scaffold `CGRM-Lab` & Implement Pure-Rust `canvas_dsl.rs` with Geometric Primitives

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\LICENSE`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\.gitignore`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\canvas_dsl.rs`

**Interfaces:**
- Produces:
  - `pub struct CanvasRender { pub width: u32, pub height: u32, pub rgba: Vec<u8>, pub rgb: Vec<u8>, pub sha256: String, pub render_ms: f64, pub code_bytes: usize }`
  - `pub struct CompiledCanvas { ... }`
  - `pub fn compile_canvas_dsl(src: &str) -> Result<CompiledCanvas, String>`
  - `pub fn render_canvas(compiled: &CompiledCanvas, width: u32, height: u32, extra_vars: &std::collections::HashMap<String, f64>) -> CanvasRender`
  - `pub fn render_canvas_code(src: &str, width: u32, height: u32, extra_vars: &std::collections::HashMap<String, f64>) -> Result<CanvasRender, String>`
  - `pub fn encode_png_rgba(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String>`

- [ ] **Step 1: Initialize `C:\Users\Jxue\Documents\CGRM-Lab` with `Cargo.toml` (`git = "https://github.com/JXUE0/CGRM.git", branch = "main"`, `eframe`, `egui`, `rayon`, `png`, `sha2`, `ureq`, `serde`, `serde_json`, `rfd`) and `.gitignore` (`/target`, `.cargo/config.toml`)**

- [ ] **Step 2: Write unit tests in `src/canvas_dsl.rs`**

Tests must pin:
- `test_deterministic_sha256_repeat`: rendering the same shader twice at `256x144` produces byte-identical `rgb` and identical `sha256`.
- `test_algebraic_parity_and_extra_vars`: algebraic gradient using `extra_vars` (`{"scale": 0.5}`) produces exact expected pixel values at corners/center.
- `test_glsl_idioms_and_separators`: parses `float d1 = hypot(x, y); let c = (d1 < 0.4 ? 1 : 0), r = c, g = fract(d1*2) b = mod(d1, 0.5)` cleanly.
- `test_geometric_primitives`: verifies `circle(x, y, 0, 0, 0.3)`, `ring(x, y, 0, 0, 0.6, 0.02)`, `rect(x, y, 0.5, 0, 0.2, 0.1)`, and `line(x, y, -0.5, -0.5, 0.5, 0.5, 0.02)` evaluate to `~1.0` inside and `~0.0` outside.
- `test_safety_bounds_and_nan_sanitization` *(Review Focus #4)*: rejects `> 700` tokens, `> 28` nesting depth, `> 48` statements, forbidden identifiers, and safely clamps `1/0`, `sqrt(-5)`, `log(-1)` to finite `[0, 255]` bytes.
- `test_png_encode_header`: `encode_png_rgba` produces valid PNG starting with `\x89PNG\r\n\x1a\n`.

- [ ] **Step 3: Implement `src/canvas_dsl.rs`**

Implement bounded zero-eval recursive-descent AST compiler + `rayon` parallel row evaluator (`y = -1.0 + 2.0 * py / (h - 1)`, `x = -aspect + 2.0 * aspect * px / (w - 1)`, `floor(clamp(v, 0.0, 1.0) * 255.0 + 0.5)`), `SHA-256` over raw `RGB8`, and anti-aliased SDF primitives:
- `circle(x, y, cx, cy, r)` → `smoothstep(r + 0.012, r - 0.004, hypot(x - cx, y - cy))`
- `ring(x, y, cx, cy, r, w)` → `exp(-((abs(hypot(x - cx, y - cy) - r) / max(w, 0.002)) ** 2))`
- `rect(x, y, cx, cy, hw, hh)` → axis-aligned box SDF with smooth edge `0.012`
- `line(x, y, x1, y1, x2, y2, w)` → point-to-segment distance SDF with smooth half-width `max(w, 0.002)`

- [ ] **Step 4: Run `cargo test` in `CGRM-Lab`**

Run: `cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml canvas_dsl`
Expected: All 6 `canvas_dsl` tests PASS.

- [ ] **Step 5: Commit in `CGRM-Lab`**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab init -b main
git -C C:\Users\Jxue\Documents\CGRM-Lab add Cargo.toml LICENSE .gitignore src/canvas_dsl.rs
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: scaffold CGRM-Lab and pure-Rust float64 canvas_dsl engine with SDF primitives"
```

---

### Task 3: Modular `Coprocessor` Registry (`coprocessor.rs` + `sci_module.rs`)

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\coprocessor.rs`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\sci_module.rs`

**Interfaces:**
- Consumes: `cgrm::engine::CgrmEngine`, `cgrm::model::CgrmModel`, `cgrm::proxy::needs_cgrm_backpack`, `canvas_dsl::{render_canvas_code, CanvasRender}`.
- Produces:
  - `pub enum RoutingMode { Auto, Always, Off }`
  - `pub struct ModuleToggles { pub sci: bool, pub canvas: bool, pub mode: RoutingMode }`
  - `pub struct TurnContext { pub engine: CgrmEngine, pub scalars: HashMap<String, f64>, pub latest_canvas: Option<(String, CanvasRender)> }`
  - `pub trait Coprocessor: Send + Sync { fn id(&self) -> &'static str; fn display_name(&self) -> &'static str; fn matches_prompt(&self, prompt: &str) -> bool; fn system_spec(&self) -> &'static str; fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &Value) -> Option<Value>; }`
  - `pub struct ModuleRegistry` with `active_ids_for_prompt(&self, prompt: &str, toggles: &ModuleToggles) -> Vec<&'static str>`, `build_system_prompt(&self, active_ids: &[&'static str]) -> String`, `dispatch_command(&self, ctx: &mut TurnContext, enabled_ids: &[&'static str], cmd: &Value) -> Value`.

- [ ] **Step 1: Write unit tests in `src/coprocessor.rs`**

Tests must pin:
- `test_auto_router_passive_vs_math_vs_visual`: `"Explain what entropy is in one sentence"` → `[]`; `"Pendulum L = 145 +/- 0.4 cm"` → `["sci"]`; `"dibuja el sistema solar con orbitas"` → `["canvas"]`; `"Compute dipole potential and draw the field"` → `["sci", "canvas"]`.
- `test_mode_off_and_always`: `RoutingMode::Off` always returns `[]`; `RoutingMode::Always` returns all toggled-on modules even for `"hello"`.
- `test_sci_to_canvas_scalar_handoff`: executing `assert` (`rad = 0.4`) via `CgrmSciModule` populates `ctx.scalars["rad"] = 0.4`, which a subsequent `canvas` command uses cleanly in `circle(x, y, 0, 0, rad)`.
- `test_explain_and_unknown_ops`: `{"op":"explain","text":"..."}` returns `{ok:true, kind:"explain"}` without falsely triggering `sci`/`canvas` flags; unknown ops return `{ok:false}`.

- [ ] **Step 2: Implement `src/sci_module.rs` and `src/coprocessor.rs`**

Implement `CgrmSciModule` (delegates `assert`/`eval`/`state` to `ctx.engine.execute_json`, mirrors numeric values into `ctx.scalars`), `CgrmCanvasModule` (English+Spanish visual/schematic keyword matcher, renders `480x270` preview via `canvas_dsl::render_canvas_code` using `ctx.scalars`, stores `CanvasRender` in `ctx.latest_canvas`, returns compact JSON metadata `{ok, kind:"canvas", width, height, sha256, render_ms, bytes}`), and `ModuleRegistry` (builds concise `<cgrm>[...]</cgrm>` system prompt mentioning exact `sci` functions and `canvas` `circle`/`ring`/`rect`/`line` primitives, explicitly asking the model to respond after `<res>` with clean structured theory/instructions/schematics).

- [ ] **Step 3: Run tests**

Run: `cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml coprocessor`
Expected: PASS.

- [ ] **Step 4: Commit**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab add src/coprocessor.rs src/sci_module.rs
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: add modular Coprocessor trait, CgrmSciModule, CgrmCanvasModule, and Auto/Always/Off router"
```

---

### Task 4: OpenAI-Compatible Streaming HTTP Client (`llm_client.rs`) with True Cancel

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\llm_client.rs`

**Interfaces:**
- Produces:
  - `pub struct EndpointConfig { pub base_url: String, pub api_key: String, pub model: String, pub temperature: f32 }`
  - `pub struct ChatMsg { pub role: String, pub content: String }`
  - `pub struct TokenUsage { pub prompt_tokens: u64, pub completion_tokens: u64, pub total_tokens: u64, pub estimated: bool }`
  - `pub struct CompletionResult { pub content: String, pub usage: TokenUsage, pub latency_ms: f64 }`
  - `pub fn fetch_models(cfg: &EndpointConfig) -> Result<Vec<String>, String>`
  - `pub fn chat_completion(cfg: &EndpointConfig, messages: &[ChatMsg], max_tokens: u32, cancel: &Arc<AtomicBool>) -> Result<CompletionResult, String>`
  - `pub fn chat_completion_stream<F: FnMut(&str)>(cfg: &EndpointConfig, messages: &[ChatMsg], max_tokens: u32, cancel: &Arc<AtomicBool>, on_delta: F) -> Result<CompletionResult, String>`

- [ ] **Step 1: Write unit tests using a mock `std::net::TcpListener` in `src/llm_client.rs`**

Tests must pin:
- `test_sse_streaming_and_usage`: streams 3 `data: {...}` SSE chunks + final usage chunk + `data: [DONE]`, invokes `on_delta` incrementally, returns concatenated content and exact `TokenUsage { estimated: false }`.
- `test_stream_options_400_fallback` *(Review Focus #2)*: mock returns HTTP 400 when `stream_options` is present and HTTP 200 SSE without `usage` on retry; client succeeds cleanly and returns `TokenUsage { estimated: true }` with non-zero estimated counts.
- `test_cancel_aborts_mid_stream`: flipping `cancel = true` during SSE stream returns `Err("Cancelled")` immediately and drops socket.
- `test_fetch_models_parses_openai_list`: parses `{"data":[{"id":"qwen3.5-9b"}]}`.

- [ ] **Step 2: Implement `src/llm_client.rs`**

Use `ureq::AgentBuilder` (connect timeout 10s, read timeout 120s). Support `/v1` normalization (`base_url` with or without trailing `/v1`), optional `Authorization: Bearer <key>`, `stream_options: {"include_usage": true}` with automatic 1-shot retry omitting `stream_options` on HTTP 400/422, line-by-line SSE parsing from `resp.into_reader()`, and immediate abort when `cancel.load(Ordering::Relaxed)` is set.

- [ ] **Step 3: Run tests**

Run: `cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml llm_client`
Expected: PASS.

- [ ] **Step 4: Commit**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab add src/llm_client.rs
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: add OpenAI-compatible SSE streaming client with usage fallback and socket cancel"
```

---

### Task 5: Multi-Round Backpack Orchestrator & A/B Compare Runner (`orchestrator.rs`)

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\orchestrator.rs`

**Interfaces:**
- Consumes: `coprocessor::{ModuleRegistry, ModuleToggles, RoutingMode, TurnContext}`, `llm_client::{EndpointConfig, ChatMsg, TokenUsage, chat_completion, chat_completion_stream}`, `cgrm::proxy::extract_cgrm_blocks`, `canvas_dsl::CanvasRender`.
- Produces:
  - `pub enum TurnStatus { CgrmUsed(Vec<String>), PassiveBypassed, OffUnassisted, CompilerTruncated(String) }`
  - `pub struct TraceStep { pub round: usize, pub raw_block: String, pub results: Vec<serde_json::Value>, pub kernel_ms: f64 }`
  - `pub struct TurnOutcome { pub reply: String, pub status: TurnStatus, pub usage: TokenUsage, pub llm_ms: f64, pub kernel_ms: f64, pub canvas_ms: f64, pub rounds: usize, pub trace: Vec<TraceStep>, pub verified_math: Option<serde_json::Value>, pub canvas_code: Option<String>, pub canvas_render: Option<CanvasRender> }`
  - `pub struct CompareOutcome { pub off: TurnOutcome, pub on: TurnOutcome, pub total_token_delta_pct: Option<f64>, pub out_token_delta_pct: Option<f64> }`
  - `pub enum ProgressEvent { StatusText(String), StreamDelta(String), CompareDelta { is_on: bool, text: String }, TurnDone(Result<TurnOutcome, String>), CompareDone(Result<CompareOutcome, String>) }`
  - `pub fn run_turn(cfg: &EndpointConfig, history: &[ChatMsg], prompt: &str, toggles: &ModuleToggles, registry: &ModuleRegistry, cancel: &Arc<AtomicBool>, mut on_event: impl FnMut(ProgressEvent)) -> Result<TurnOutcome, String>`
  - `pub fn run_compare(cfg: &EndpointConfig, history: &[ChatMsg], prompt: &str, toggles: &ModuleToggles, registry: &ModuleRegistry, cancel: &Arc<AtomicBool>, tx: std::sync::mpsc::Sender<ProgressEvent>)`

- [ ] **Step 1: Write unit tests using a scripted mock OpenAI server in `src/orchestrator.rs`**

Tests must pin:
- `test_passive_bypass_zero_system_injection`: verifies upstream receives zero `<cgrm>` system message and returns `TurnStatus::PassiveBypassed`.
- `test_multi_round_self_correction_and_token_sum`: Round 1 emits `<cgrm>[{"op":"assert","s":"d","r":"v","o":10,"unit":"m"},{"op":"assert","s":"t","r":"v","o":2,"unit":"s"},{"op":"eval","code":"d+t"}]</cgrm>` (`ERR_DIMENSION_MISMATCH`), Round 2 corrects to `d/t` (`5 m/s`), Round 3 streams final prose; verifies `usage.total_tokens == round1 + round2 + round3` and `TurnStatus::CgrmUsed(["sci"])`.
- `test_combined_sci_and_canvas_turn`: emits both `eval` and `canvas`, verifies `TurnStatus::CgrmUsed(["sci", "canvas"])`, populated `verified_math`, and non-empty `canvas_render`.
- `test_truncated_cgrm_json_surfaces_error` *(Review Focus #1)*: LLM emits `<cgrm>[{"op":"canvas","code":"r=x` (unclosed JSON); verifies `TurnStatus::CompilerTruncated(_)` (NOT `PassiveBypassed`) and raw output preserved in `trace`.
- `test_compare_honest_token_deltas`: when `on` uses CGRM, computes both `total_token_delta_pct` and `out_token_delta_pct`; when `on` is bypassed, both deltas are `None`.

- [ ] **Step 2: Implement `src/orchestrator.rs`**

Accumulate exact `TokenUsage` across all rounds. Run tool-compilation rounds non-streaming (fast JSON extraction), and stream the final answer (or passive/`Off` turn) via `chat_completion_stream`. For `run_compare`, spawn two threads (`Off` vs `toggles` with `mode = Auto` or `Always`) sharing `cancel` and join them to emit `CompareDone`.

- [ ] **Step 3: Run tests**

Run: `cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml orchestrator`
Expected: PASS.

- [ ] **Step 4: Commit**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab add src/orchestrator.rs
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: add multi-round CGRM backpack orchestrator and parallel A/B compare runner"
```

---

### Task 6: Unbreakable Scientific Formatter (`format.rs`) & Local Persistence (`storage.rs`)

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\format.rs`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\storage.rs`

**Interfaces:**
- Produces (`format.rs`):
  - `pub enum RichBlock { Heading { level: u8, text: String }, Paragraph(String), BulletItem { marker: String, text: String }, CodeBlock { lang: String, code: String } }`
  - `pub fn clean_scientific_math(text: &str) -> String`
  - `pub fn parse_rich_blocks(markdown: &str) -> Vec<RichBlock>`
  - `pub fn render_rich_blocks(ui: &mut egui::Ui, markdown: &str, id_salt: &str)`
- Produces (`storage.rs`):
  - `pub struct AppConfig { pub endpoint: EndpointConfig, pub remember_api_key: bool, pub toggles: ModuleToggles, pub proxy_port: u16 }`
  - `pub struct StoredTurn { ... }` & `pub struct ChatSession { pub id: String, pub title: String, pub turns: Vec<StoredTurn> }`
  - `pub fn app_data_dir() -> PathBuf`
  - `pub fn load_config() -> AppConfig` / `pub fn save_config(cfg: &AppConfig) -> Result<(), String>`
  - `pub fn load_sessions() -> Vec<ChatSession>` / `pub fn save_session(s: &ChatSession) -> Result<(), String>` / `pub fn delete_session(id: &str)`
  - `pub fn save_deterministic_render(sha256: &str, width: u32, height: u32, rgba: &[u8]) -> Result<PathBuf, String>`

- [ ] **Step 1: Write unit tests in `src/format.rs` and `src/storage.rs`**

Tests must pin:
- `test_clean_scientific_math`: converts `\[ T = 2\pi\sqrt{\frac{L}{g}} \pm 0.004 \]` into readable Unicode `T = 2π√((L) / (g)) ± 0.004`, converts `\times`, `\approx`, `\sigma`, `\lambda`, `\Delta`, `\rightarrow`.
- `test_parse_rich_blocks_schematics_and_malformed_input` *(Review Focus #3)*: parses headings (`### Steps`), numbered instructions (`1. Connect...`), bullet lists, ASCII schematic inside fenced ```` ```text ```` block, unclosed fence at EOF (never panics or drops content), and a 2,000-character unbroken token without panicking.
- `test_config_strips_api_key_when_not_remembered`: saving `AppConfig` with `remember_api_key: false` writes `""` for `api_key` on disk; `remember_api_key: true` persists it.
- `test_session_roundtrip_tempdir`: saves, reloads, and deletes a `ChatSession` cleanly.

- [ ] **Step 2: Implement `src/format.rs` and `src/storage.rs`**

In `format.rs`, render headings, wrapped paragraphs, indented bullet/numbered instructions, and dark-bordered monospace code/schematic panels (`egui::ScrollArea::horizontal()` + `Copy` button) so ASCII schematics, equations, and long tokens never blow out the chat column. In `storage.rs`, use `%APPDATA%\cgrm-lab` (Windows) / `$HOME/.config/cgrm-lab` (fallback), storing `config.json`, `sessions/<id>.json`, and `renders/<sha256_prefix>.png`.

- [ ] **Step 3: Run tests**

Run: `cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml format; cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml storage`
Expected: PASS.

- [ ] **Step 4: Commit**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab add src/format.rs src/storage.rs
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: add unbreakable scientific block formatter and local config/session persistence"
```

---

### Task 7: Optional Stoppable Loopback Proxy (`proxy_bridge.rs`)

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\proxy_bridge.rs`

**Interfaces:**
- Consumes: `orchestrator::run_turn`, `coprocessor::{ModuleRegistry, ModuleToggles}`, `llm_client::{EndpointConfig, ChatMsg, fetch_models}`, `storage::save_deterministic_render`.
- Produces:
  - `pub struct SharedProxyState { pub endpoint: EndpointConfig, pub toggles: ModuleToggles }`
  - `pub struct ProxyTelemetryEvent { pub cgrm_used: bool, pub ops: Vec<String>, pub prompt_tokens: u64, pub completion_tokens: u64, pub total_tokens: u64, pub kernel_ms: f64, pub canvas_ms: f64 }`
  - `pub struct ProxyHandle` with `pub fn start(port: u16, state: Arc<RwLock<SharedProxyState>>, registry: Arc<ModuleRegistry>, telemetry_tx: Sender<ProxyTelemetryEvent>) -> Result<Self, String>` and `pub fn stop(&mut self)` (joins listener thread cleanly and releases port).

- [ ] **Step 1: Write unit tests in `src/proxy_bridge.rs`**

Tests must pin:
- `test_proxy_start_health_and_clean_stop` *(Review Focus #5)*: binds ephemeral `127.0.0.1:0` (or free port), verifies `GET /health` returns 200 JSON, rejects non-loopback `Origin: https://evil.example` with 403, calls `handle.stop()`, and verifies the port can immediately be re-bound.
- `test_proxy_uses_studio_api_key_and_returns_canvas_metadata` *(Review Focus #5)*: client sends `Authorization: Bearer sk-local` to `POST /v1/chat/completions`, mock upstream verifies it received `Bearer real-studio-key`, proxy runs `CGRM-Sci + CGRM-Canvas`, saves PNG, returns `x_cgrm_backpack` containing `canvas.path` & `canvas.sha256`, and emits a `ProxyTelemetryEvent` on `telemetry_tx`.

- [ ] **Step 2: Implement `src/proxy_bridge.rs`**

Bind strictly to `127.0.0.1:{port}` with `set_nonblocking(true)` and 50 ms accept polling on `stop_flag: Arc<AtomicBool>`. Support `OPTIONS`, `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (supporting both JSON and OpenAI SSE response formatting when caller sets `"stream": true`). Auth policy: use `SharedProxyState.endpoint.api_key` when non-empty; otherwise forward incoming `Authorization` header.

- [ ] **Step 3: Run tests**

Run: `cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml proxy_bridge`
Expected: PASS.

- [ ] **Step 4: Commit**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab add src/proxy_bridge.rs
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: add stoppable loopback proxy bridge with shared telemetry and canvas PNG metadata"
```

---

### Task 8: Pure-Rust 3-Pane `egui` Studio UI (`app.rs`, `main.rs`), Docs & Release Verification

**Files:**
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\app.rs`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\src\main.rs`
- Create: `C:\Users\Jxue\Documents\CGRM-Lab\README.md`

**Interfaces:**
- Consumes: `canvas_dsl`, `coprocessor`, `llm_client`, `orchestrator`, `format`, `storage`, `proxy_bridge`.
- Produces: Native Windows/cross-platform desktop binary `cgrm-lab.exe` implementing the full 3-pane Atomic Chat dark scientific UI specified in Section 4.2 of the design doc.

- [ ] **Step 1: Implement `src/app.rs` and `src/main.rs`**

Key UI elements (all non-blocking, dark editorial palette `#111317` / `#181B22` / `#1E232D` / Tourmaline Teal `#14B8A6` / Oxide Red `#EF4444`):
- **Left Sidebar (collapsible):** `+ New Chat`, Endpoint quick presets (`Foundry Local 127.0.0.1:1337/v1`, `Ollama 127.0.0.1:11434/v1`, `llama.cpp 127.0.0.1:8080/v1`, `Custom`), Base URL, masked API Key + `Remember key` checkbox, `Refresh` models + model selector/input, 7 one-click scientific & schematic presets (1. Pendulum ± Error, 2. N₂ RMS Speed at 25 °C, 3. Electric Dipole + Equipotential Plot + Theory, 4. Solar System Orbital Diagram + Kepler Law, 5. RC Circuit Step-by-Step Schematic + Time Constant, 6. Kepler Root + Gaussian Integral, 7. Passive Chat baseline), and saved sessions list.
- **Center Chat Panel:** Scrollable transcript using `format::render_rich_blocks` for clean theory/instructions/schematics/math, per-turn status badge (`CGRM USED · ...` / `PASSIVE · CGRM Bypassed` / `OFF · Unassisted` / `COMPILER TRUNCATED`), verified math callout card (`value ± err_rss [unit]`, rel err, dominant source), live `480×270` `egui::TextureHandle` canvas card with `SHA-256` prefix + background `Save 480p` / `Export 1080p` / `Export 4K` PNG buttons (`rfd::FileDialog`), collapsible `<cgrm> → <res>` trace, A/B Compare split card with `Keep On / Keep Off in context` switch and honest `total tok` + `out tok` deltas, and bottom composer (`Send`, `Compare Off vs On`, `Cancel`).
- **Right Telemetry & Backpack Panel (collapsible):** `[x] CGRM-Sci` & `[x] CGRM-Canvas` toggles, `Auto | Always | Off` selector, live session telemetry (UI turns, Proxy calls, active vs passive ratio, cumulative in/out/total tokens, avg kernel & canvas ms), Loaded Kernel badges (`SI 7-dim`, `CODATA 2022`, `IUPAC 118`, `Cl(0,0,1) AD`, `Canvas f64 + rayon`), and `Local Proxy (127.0.0.1:<port>)` Start/Stop toggle.

- [ ] **Step 2: Write concise English `README.md` documenting architecture, build, presets, and ecosystem links (`CGRM`, `CGRM-Canvas`, `CGRM-Sci-LoRA`)**

- [ ] **Step 3: Run full test suite and optimized release build**

Run:
```powershell
cargo test --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml
cargo build --release --manifest-path C:\Users\Jxue\Documents\CGRM-Lab\Cargo.toml
```
Expected: All tests PASS with 0 warnings; `target\release\cgrm-lab.exe` builds cleanly (~5–12 MB).

- [ ] **Step 4: Commit in `CGRM-Lab`**

```powershell
git -C C:\Users\Jxue\Documents\CGRM-Lab add src/app.rs src/main.rs README.md
git -C C:\Users\Jxue\Documents\CGRM-Lab commit -m "feat: implement 3-pane pure-Rust egui CGRM-Lab studio UI and docs"
```

---

## Self-Review Check
- **Spec coverage:** Phase 1 purification (`Task 1`), pure-Rust `canvas_dsl` + primitives (`Task 2`), modular `Coprocessor` + `sci→canvas` handoff (`Task 3`), SSE streaming + abortable cancel (`Task 4`), multi-round orchestrator + honest A/B compare (`Task 5`), unbreakable scientific/schematic formatter + persistence (`Task 6`), stoppable Option-1 loopback proxy (`Task 7`), 3-pane `egui` UI + release build (`Task 8`). Zero uncovered requirements.
- **Review Focus coverage:** All 5 failure modes explicitly pinned in Tasks 2, 4, 5, 6, and 7.
- **Type consistency:** `EndpointConfig`, `ChatMsg`, `TokenUsage`, `ModuleToggles`, `RoutingMode`, `TurnContext`, `TurnOutcome`, `CompareOutcome`, `ProgressEvent`, `CanvasRender`, `SharedProxyState`, `ProxyTelemetryEvent` match identically across every task's Interfaces block.
