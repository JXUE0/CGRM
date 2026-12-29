# CGRM-Lab — Pure-Rust Exact-Science Chat & Backpack Studio Design

**Date:** 2026-12-29  
**Author:** Xue Studios (JXUE0)  
**Status:** Approved (with user addition: rich unbreakable rendering for combined images + theory + math + schematics/instructions)

---

## 1. Intent & Why

Today the deterministic scientific engine (`JXUE0/CGRM`) embeds an HTML workbench (`cgrm-rs/src/ui.html`), mixing presentation code into a core verifier repository. Meanwhile, testing whether CGRM actually improves accuracy and saves tokens across arbitrary local or cloud LLMs requires either using the public Cloudflare Arena (fixed to two cloud models) or juggling separate CLI tools.

The goal is twofold:
1. **Keep engine repos pure:** Strip the embedded web UI (`ui.html` and the `ui` browser-launch mode) out of `JXUE0/CGRM`, exposing `cgrm-rs` cleanly as both a headless CLI/MCP/proxy binary and a reusable Rust library crate (`src/lib.rs`).
2. **Build `JXUE0/CGRM-Lab` (`C:\Users\Jxue\Documents\CGRM-Lab`):** A standalone, ultra-lightweight **100% pure-Rust (`egui` / `eframe`)** desktop environment focused on exact science. It functions as a clean multi-turn chat client (inspired by Atomic Chat) that connects to **any OpenAI-compatible LLM** and acts as an intelligent **CGRM backpack/harness**—letting the user toggle deterministic coprocessor modules on/off, verify whether CGRM actually executed on every turn, inspect exact token consumption and kernel latency, and render deterministic `CGRM-Canvas` `float64` visuals directly on GPU textures with 1080p/4K PNG export.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Pure-Rust single binary:** Zero browser, zero WebView, zero Python runtime. Target release binary under ~10 MB, instant startup (< 200 ms), low idle RAM.
- **Model-agnostic OpenAI-compatible client:** Works with Foundry Local (`http://127.0.0.1:1337/v1`), Ollama (`http://127.0.0.1:11434/v1`), `llama.cpp` server (`http://127.0.0.1:8080/v1`), vLLM, OpenRouter, OpenAI, or any custom base URL + optional Bearer API key. Auto-discovers `/models` with manual model override.
- **Clean multi-turn chat + selective backpack:** Normal conversational turns bypass CGRM completely (`0` extra tokens, `0 ms` overhead) when `Auto` routing is enabled. Scientific/mathematical/visual turns activate the enabled coprocessors automatically.
- **Honest per-turn observability:** Every assistant response clearly displays:
  - Status badge: **`CGRM USED · Math float64`**, **`CGRM USED · CGRM-Canvas`**, **`CGRM USED · Math + Canvas`**, or **`PASSIVE · CGRM Bypassed`** (or **`OFF · Unassisted`**).
  - Exact prompt/completion/total tokens reported by the LLM API (falling back to marked `~est` only if upstream omits `usage`), plus verify rounds and deterministic kernel/render time in milliseconds.
  - Collapsible raw `<cgrm> → <res>` execution trace for full scientific auditability.
- **Inline deterministic `CGRM-Canvas` rendering:** Native pure-Rust `float64` safe AST shader evaluator (zero `eval()`, multi-threaded via `rayon`) uploading `RGBA8` buffers directly to `egui::TextureHandle` (16:9 `480×270` live preview + non-blocking `Save PNG (480p / 1080p / 4K)` + exact `SHA-256` hash over raw RGB8 bytes).
- **On-demand A/B token & accuracy check:** A lightweight **`Compare (Off vs On)`** send action in the chat composer that runs the current prompt in parallel against the same LLM with CGRM **Off** vs **Enabled Modules**, displaying side-by-side answers, accuracy/units, and real token savings (never claiming savings if CGRM was bypassed).
- **Optional headless loopback proxy:** Toggleable `127.0.0.1:<port>` OpenAI-compatible proxy inside `CGRM-Lab` sharing the active module toggles so external apps can also route through the studio.
- **Unbreakable scientific response layout (User Requirement):** Assistant messages combining verified math callouts, rendered `CGRM-Canvas` images, theoretical explanations, step-by-step instructions, and text/ASCII schematics must render cleanly without layout overflow or crashes—via a dedicated pure-Rust scientific block formatter (`src/format.rs`) supporting headings, bullet/numbered lists, fenced code/schematic blocks with copy buttons, bold/inline code, and clean LaTeX-to-Unicode math rendering. Includes built-in presets specifically testing combined image + theory + math and technical schematics/instructions.

### Non-Goals
- Hosting or running LLM weights inside `CGRM-Lab` (no embedded `llama.cpp`/GGUF runtime in v1; connects to any external local/remote OpenAI-compatible server).
- Photorealistic / diffusion image generation (canvas is strictly deterministic `float64` mathematical synthesis).
- Cloud sync, user accounts, or multi-user networking (local-first desktop workstation tool).
- Full Markdown/LaTeX math-typesetting engine (clean monospaced/Unicode scientific formatting and structured verified callout cards are preferred over heavy TeX dependencies).

### Anti-Goals (Failure Conditions)
- **Polluting engine repos:** Leaving GUI assets inside `JXUE0/CGRM`, `JXUE0/CGRM-Canvas`, or `JXUE0/CGRM-Sci-LoRA`.
- **Fake token savings:** Reporting token reductions when CGRM emitted `[]` or failed verification.
- **UI freezing:** Blocking the `egui` render thread during HTTP LLM calls, multi-round backpack verification, or 4K PNG exports.
- **Unsafe evaluation or network exposure:** Any `eval()`/shell execution for DSLs, or binding the optional proxy to `0.0.0.0` instead of `127.0.0.1`.

---

## 3. Architectural Approaches Considered

| Approach | Description | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. In-process Rust crates + modular `Coprocessor` trait** | `JXUE0/CGRM` exposes `cgrm-rs/src/lib.rs`; `CGRM-Lab` links `cgrm` directly in memory and implements native Rust `CGRM-Canvas` (`f64` + `rayon`) behind a clean `Coprocessor` trait that can also wrap future external CLI/MCP modules. | Single ~6–8 MB native binary, zero Python, zero subprocess IPC latency (`< 1 ms` math, `~15–40 ms` canvas), direct GPU texture upload. Requires adding an adapter later if a non-Rust module is needed. | **Selected by user** |
| **B. Decoupled `egui` host spawning external CLIs/MCP** | `CGRM-Lab` only handles chat/UI and spawns `cgrm.exe` and Python `cgrm-canvas` via `stdin/stdout`. | Plug-and-play across languages, but requires installing multiple binaries + Python, adds process startup overhead, and complicates distribution. | Rejected |

---

## 4. Technical Design

### 4.1 Phase 1 — Purify `JXUE0/CGRM` (`cgrm-rs`)
- **Delete:** `cgrm-rs/src/ui.html`.
- **Modify `cgrm-rs/src/proxy.rs`:**
  - Remove `const UI_HTML` and the `GET /` HTML route (return a concise JSON status payload `{"service":"cgrm-proxy","status":"ok"}` on `GET /` or `/health`).
  - Expose reusable public helpers (`needs_cgrm_backpack`, `extract_cgrm_blocks`, `execute_cgrm_blocks`, `ProxyConfig`, `run_proxy_server`) cleanly for library callers.
- **Modify `cgrm-rs/src/main.rs`:**
  - Remove the `"ui"` mode and browser-opening OS commands (`cmd /C start`, `open`, `xdg-open`).
  - Default no-argument invocation prints concise CLI usage (`cgrm <mcp|exec|proxy|bench|init>`) and exits cleanly instead of launching a browser or hanging on stdin.
- **Add `cgrm-rs/src/lib.rs` & update `cgrm-rs/Cargo.toml`:**
  - Add `[lib] name = "cgrm" path = "src/lib.rs"` alongside `[[bin]] name = "cgrm" path = "src/main.rs"`.
  - Re-export `pub mod dsl; pub mod dual; pub mod engine; pub mod model; pub mod proxy; pub mod schema; pub mod science;`.
  - Verify all existing `cargo test` unit tests pass.

### 4.2 Phase 2 — Standalone Repository `JXUE0/CGRM-Lab`
Location: `C:\Users\Jxue\Documents\CGRM-Lab` (independent Git repo + MIT license + English technical docs).

#### Crate Dependency on `cgrm` (Builder-Resolved Call)
- **Push order:** Phase 1 (`cgrm-rs/src/lib.rs` + `ui.html` removal) is committed and pushed to `https://github.com/JXUE0/CGRM.git` **before** finalizing Phase 2.
- `CGRM-Lab/Cargo.toml` depends cleanly on `cgrm = { git = "https://github.com/JXUE0/CGRM.git", branch = "main" }` so standalone external clones build with zero manual setup. Local offline iteration can optionally use a gitignored `.cargo/config.toml` `[patch]` pointing to `../CGRM/cgrm-rs`.

#### Core Crates (Pure Rust, Minimal Footprint)
- `eframe` / `egui` (native desktop UI + GPU texture rendering via `glow`).
- `cgrm` (in-process SI units, CODATA 2022, IUPAC `molar_mass`, `Cl(0,0,1)` dual error propagation, `solve`, `integrate`, bitwise `u32`).
- `rayon` (parallel row rendering for `CGRM-Canvas` `float64` shaders).
- `png` + `sha2` (deterministic PNG export & `SHA-256` verification over raw `RGB8`).
- `ureq` + `serde` / `serde_json` (blocking HTTP calls on worker threads with SSE line streaming via `resp.into_reader()`, zero Tokio async bloat).
- `rfd` (native OS Save File dialog for exporting PNGs).

#### Module Structure (`src/`)
```text
CGRM-Lab/
├── Cargo.toml
├── README.md
├── LICENSE
└── src/
    ├── main.rs            # eframe entry point, dark editorial theme, window config
    ├── app.rs             # EgUI 3-column UI state, channel polling, layout, A/B view
    ├── coprocessor.rs     # Coprocessor trait + ModuleRegistry (Auto/Always/Off router)
    ├── sci_module.rs      # Wraps cgrm::CgrmEngine (SI, CODATA, IUPAC, Dual, solvers)
    ├── canvas_dsl.rs      # Safe zero-eval float64 shader AST parser + rayon RGB8 renderer + SHA-256
    ├── llm_client.rs      # OpenAI-compatible HTTP client (/models, /chat/completions, usage parsing)
    ├── orchestrator.rs    # Background turn runner: single-turn backpack loop + A/B parallel runner
    ├── proxy_bridge.rs    # Optional 127.0.0.1 loopback proxy sharing current module toggles
    └── storage.rs         # Local JSON session persistence + endpoint config (API key opt-in)
```

#### Coprocessor Architecture (`coprocessor.rs`)
```rust
pub enum RoutingMode {
    Auto,   // Deterministic zero-LLM router decides per turn
    Always, // Inject active module specs on every turn
    Off,    // Pure unassisted LLM baseline (0 extra tokens)
}

pub struct TurnContext {
    pub engine: cgrm::engine::CgrmEngine,         // Ephemeral per-turn verifier state
    pub scalars: std::collections::HashMap<String, f64>, // Shared sci -> canvas numeric bindings
}

pub trait Coprocessor: Send + Sync {
    fn id(&self) -> &'static str;
    fn display_name(&self) -> &'static str;
    fn matches_prompt(&self, prompt: &str) -> bool;
    fn system_spec(&self) -> &'static str;
    fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &serde_json::Value) -> Option<serde_json::Value>;
}
```
- **Per-turn state scope (Builder-Resolved Call):** `TurnContext` starts fresh on every turn (matching `cgrm-rs/src/proxy.rs`), preventing stale `ERR_CONTRADICTION` collisions when a user changes variable values in follow-up messages. Numeric values asserted or computed by `CgrmSciModule` are exported into `TurnContext.scalars` so a `canvas` shader emitted in the same turn can reference them directly.
- **`CgrmSciModule` (`id = "sci"`):** Handles `assert` (with optional `err` and `unit`) and `eval` (exact `float64`, SI dimensions, `Cl(0,0,1)` RSS error, `molar_mass`, `solve`, `integrate`, `rotr32`/`add_mod32`). Matches prompts via `cgrm::proxy::needs_cgrm_backpack` (English & Spanish scientific keywords, units, math operators, `±`).
- **`CgrmCanvasModule` (`id = "canvas"`):** Handles `canvas` (`code` → safe AST validation + `float64` `rayon` rendering to `RGB8` + `SHA-256`). Supports the hardened DSL syntax (`x`, `y`, `aspect`, `pi`, `tau`, `e`, `;`/`,`/space assignment separation, optional `let`/`var`/`float` tolerance, ternary `?:`, `%`/`mod`, `sqrt`, `sin`, `cos`, `tan`, `exp`, `log`, `abs`, `inv`, `floor`, `ceil`, `fract`, `sign`, `round`, `pow`, `atan2`, `step`, `hypot`, `length`, `min`, `max`, `clamp`, `smoothstep`, `mix`) **plus geometric diagram primitives** (`circle(x, y, cx, cy, r)`, `ring(x, y, cx, cy, r, w)`, `rect(x, y, cx, cy, hw, hh)`, `line(x, y, x1, y1, x2, y2, w)`) returning crisp anti-aliased `[0, 1]` coverage masks so LLMs can draw clean scientific diagrams, orbits, and geometric layouts concisely. Matches English & Spanish visual/diagram keywords (`draw`, `plot`, `visualize`, `render`, `diagram`, `dibuja`, `grafica`, `visualiza`, `representa`, `crea una representacion`, `orbita`, `campo`, `onda`, `fractal`).
- **Execution Loop & Streaming (`orchestrator.rs`, Builder-Resolved Call):**
  1. Inspects `RoutingMode` and enabled modules.
  2. **SSE Streaming & True Cancel:** Passive (`Auto` bypassed), `Off`, and final synthesis turns request `stream: true` (with `stream_options: {"include_usage": true}` and automatic fallback if an upstream server rejects `stream_options`), reading SSE chunks line-by-line via `ureq`'s `into_reader()` and sending incremental deltas to `egui` (`ctx.request_repaint()`). Clicking **`Cancel`** flips an `Arc<AtomicBool>` stop flag and drops the HTTP reader/TCP socket immediately so single-slot local servers (Foundry Local, Ollama, `llama.cpp`) abort generation right away. Intermediate `<cgrm>` tool-compilation rounds run non-streaming (`stream: false`) for clean tag extraction.
  3. If `Off` or (`Auto` and no enabled module matches prompt): forwards raw conversation directly to upstream LLM with **zero** system prompt injection, marks turn `PASSIVE · CGRM Bypassed` (or `OFF · Unassisted`), records exact `usage` tokens.
  4. If active: prepends compact system instruction containing ONLY the specs of matched/enabled modules (`sci`, `canvas`, or both), asking the model to emit `<cgrm>[...]</cgrm>` and stop.
  5. Runs up to `MAX_ROUNDS = 3` in-memory verification rounds: extracts `<cgrm>...</cgrm>`, dispatches each command to the matching `Coprocessor` against `TurnContext` (accumulating exact `kernel_ms` and `canvas_ms` and keeping verified results + rendered RGB8 buffer), sends `<res>...</res>` back to the LLM for self-correction (on `ERR_DIMENSION_MISMATCH` / `ERR_PHYSICAL_BOUND` / syntax errors) or concise final synthesis.
  6. Records cumulative `prompt_tokens`, `completion_tokens`, and `total_tokens` across all rounds so multi-round overhead is 100% transparent—never hidden.
  7. Marks `cgrm_used = true` ONLY if at least one `sci` or `canvas` command succeeded (`ok == true`).

#### Optional Local Loopback Proxy Contract (`proxy_bridge.rs`, User-Approved Option 1)
- Runs a dedicated, cleanly stoppable HTTP server on `127.0.0.1:<port>` (polling non-blocking `TcpListener` with an `Arc<AtomicBool>` shutdown flag—separate from `cgrm::proxy::run_proxy_server` so it can start/stop cleanly from the UI and invoke `CGRM-Lab`'s `orchestrator`).
- **Upstream & Auth:** Always forwards using `CGRM-Lab`'s configured upstream Base URL and API key (ignoring dummy client keys such as `sk-local`), unless no API key is configured in `CGRM-Lab`, in which case an incoming `Authorization` header is passed through.
- **Module Execution & Canvas Return:** Shares `CGRM-Lab`'s live module toggles (`CGRM-Sci`, `CGRM-Canvas`, `Auto/Always/Off`). When external OpenAI-API clients trigger `CGRM-Canvas`, `proxy_bridge.rs` renders the `480×270` PNG deterministically to `%APPDATA%\cgrm-lab\renders\<sha256_prefix>.png` and returns `{ "kind": "canvas", "sha256": "...", "path": "...", "render_ms": ... }` inside `x_cgrm_backpack` (and injects a concise verified note into the assistant reply if applicable) without bloating JSON responses with megabytes of base64.
- **Shared Telemetry:** Every completed proxy request posts a telemetry event into `CGRM-Lab`'s shared channel so the Right Inspector's Session Telemetry updates live with both UI and proxy traffic (with a small counter separating `UI turns` vs `Proxy calls`).

#### UI Layout (`app.rs` — Atomic Chat Dark Scientific Aesthetic)
Three-pane layout matching the user's preferred clean dark aesthetic (deep charcoal `#111317` canvas, `#181B22` panels, `#1E232D` cards, Tourmaline Teal `#14B8A6` verified accents, Oxide Red `#EF4444` error/bypassed alerts, crisp monospace telemetry):
1. **Left Sidebar (~230 px, collapsible):**
   - Header (`CGRM-Lab v0.1`) + **`+ New Chat`** button.
   - **LLM Endpoint section:** Quick preset selector (`Foundry Local`, `Ollama`, `llama.cpp`, `OpenAI / Custom`), Base URL text field, optional API Key (masked), `Refresh Models` button + Model dropdown/input.
   - **Scientific Presets:** 6 one-click prompts (Pendulum ± Error, N₂ Gas RMS Speed, Kepler Root, Gaussian Integral, Electric Dipole + Canvas, Solar System Canvas, Passive Chat).
   - **Recent Chats:** Clickable local sessions with delete action.
2. **Center Chat Area (flexible width):**
   - Scrollable multi-turn transcript.
   - Each assistant turn shows:
     - Top badge bar: **`CGRM USED · Math float64`** / **`CGRM USED · CGRM-Canvas`** / **`CGRM USED · Math + Canvas`** / **`PASSIVE · CGRM Bypassed`** / **`OFF · Unassisted`** + per-turn token pill (`in / out tok`) + latency (`LLM s · kernel ms`).
     - Verified Math Callout Card (when `sci` ran): large monospace `value ± err_rss [SI unit]`, relative error, dominant uncertainty source.
     - Inline `CGRM-Canvas` Frame (when `canvas` ran): crisp `480×270` GPU texture, `SHA-256` prefix, render time, and **`Save 480p` / `Export 1080p` / `Export 4K`** buttons (background-threaded so UI stays responsive).
     - Assistant final text response.
     - Collapsible `<cgrm> → <res>` JSON audit drawer.
   - When the user clicks **`Compare (Off vs On)`** (Builder-Resolved Call): renders a clean side-by-side split card inside the turn showing **Unassisted (Off)** vs **With Backpack (On)**. By default the **`On`** response is adopted into subsequent multi-turn context, with a 1-click **`Keep Off in context` / `Keep On in context`** toggle on the split card. Token telemetry displays **both** `total_tokens` (`in + out` across all rounds, shown as the headline net cost delta) and `completion_tokens` (`out tok`), and displays `N/A (CGRM bypassed)` whenever `cgrm_used == false`.
   - Bottom Composer: Multi-line prompt box (`Ctrl+Enter` or `Enter` to send, `Shift+Enter` newline), **`Send`** primary button, **`Compare Off vs On`** secondary button, and **`Cancel`** while running.
3. **Right Inspector Panel (~270 px, collapsible):**
   - **Active Backpack Modules:** Checkboxes for `CGRM-Sci (SI + Cl(0,0,1))` and `CGRM-Canvas (f64 Shader)`, plus `Auto | Always | Off` segmented switch.
   - **Session Telemetry:** Total prompt/completion tokens, active vs passive turns ratio, cumulative CGRM calls, average kernel ms, average canvas ms, and A/B token savings summary.
   - **Loaded Deterministic Kernel:** Read-only badges (`SI 7-dim`, `CODATA 2022 (17)`, `IUPAC (118)`, `Cl(0,0,1) AD`, `Canvas f64 + rayon`).
   - **Optional Local Proxy:** Port field (`8765`), Start/Stop toggle (`127.0.0.1:8765/v1`).

#### Security & Determinism Guarantees
- **Zero `eval()` / zero shell execution:** Both `cgrm` DSL and `canvas_dsl` parse into bounded ASTs (max tokens, max depth, max statements).
- **Loopback-only proxy:** Optional proxy binds strictly to `127.0.0.1`.
- **Credential safety:** API keys are masked in UI; local config persistence saves endpoint URL/model/preferences to `%APPDATA%\cgrm-lab\config.json` (or OS config dir) and only persists an API key if the user explicitly checks "Remember API key" (off by default).
- **Deterministic Canvas parity (Builder-Resolved Call):** `canvas_dsl.rs` uses Rust `std` IEEE-754 `f64` with the grid formula `y = -1.0 + 2.0 * py / (h - 1)` and `x = -aspect + 2.0 * aspect * px / (w - 1)`, `floor(clamp(v, 0, 1) * 255 + 0.5)`, and `SHA-256` over raw `RGB8` bytes. It guarantees **100% Rust-internal bit-exact determinism** (identical `SHA-256` across repeated runs and threads), bit-exact `SHA-256` parity with Python `CGRM-Canvas` on algebraic/non-boundary reference shaders, and `<= 1 LSB` pixel tolerance vs PyTorch MKL/CUDA on transcendental-heavy shaders where platform `libm` implementations can differ by 1 ULP.

---

## 5. Verification Strategy

1. **In `JXUE0/CGRM`:**
   - `cargo test` passes with `ui.html` removed and `src/lib.rs` exposed.
   - `cgrm.exe` (no args) prints clean usage and exits `0`; `cgrm exec` and `cgrm proxy` work identically.
2. **In `JXUE0/CGRM-Lab`:**
   - Unit tests for `canvas_dsl.rs` verifying bit-exact `SHA-256` parity against `CGRM-Canvas` Python output on a reference shader, plus tests for GLSL/JS idiom tolerance (`let`/`float`, `,`, `?:`, `mod`, `fract`, `hypot`) and safety bounds (depth/token/statement rejection).
   - Unit tests for `coprocessor.rs` router (`Auto` passive chat vs Spanish/English math & visual triggers, `Always`, `Off`).
   - Unit tests for `orchestrator.rs` multi-round `<cgrm>` interception and honest `cgrm_used` / token aggregation using a mock local HTTP server.
   - `cargo build --release` succeeds cleanly with zero warnings, and manual smoke test launching the native window against local Foundry Local (`http://127.0.0.1:1337/v1`).

---

## 6. Left to the Builder

- Exact `egui` widget spacing, font sizing, and minor visual styling details within the dark charcoal + Tourmaline Teal palette.
- Exact Cargo crate minor versions (`eframe 0.29+` / `0.31+`, `rayon`, `png`, `rfd`) compatible with installed Rust `1.100.1` on Windows MSVC.
- Exact session JSON file schema under the OS local data directory.
