# CGRM — Clifford Geometric Relational Model (Stateful Verifier Coprocessor)

[![Live Arena](https://img.shields.io/badge/Live%20Arena-cgrm.xuestudios.com-0F5C5C?style=flat-square)](https://cgrm.xuestudios.com/#arena)
[![HF Weights](https://img.shields.io/badge/Hugging%20Face-XueStudios%2FCGRM--Cl128--ES-0F5C5C?style=flat-square)](https://huggingface.co/XueStudios/CGRM-Cl128-ES)
[![HF Space](https://img.shields.io/badge/HF%20Space-XueStudios%2FCGRM--Verifier-0F5C5C?style=flat-square)](https://huggingface.co/spaces/XueStudios/CGRM-Verifier)
[![License: MIT](https://img.shields.io/badge/License-MIT-12151C?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)
[![Rust cgrm-rs](https://img.shields.io/badge/Rust-cgrm--rs%201.1.0-B43E2F?style=flat-square)](cgrm-rs/Cargo.toml)
[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-0F5C5C?style=flat-square)](https://github.com/JXUE0/CGRM/releases/tag/v1.1.0)

> **Web & Live Arena:** [https://cgrm.xuestudios.com/](https://cgrm.xuestudios.com/) · [Live Arena](https://cgrm.xuestudios.com/#arena) · [HF Weights (`43,954` nodes)](https://huggingface.co/XueStudios/CGRM-Cl128-ES) · [HF Space](https://huggingface.co/spaces/XueStudios/CGRM-Verifier) · [Xue Studios](https://xuestudios.com/)

**CGRM** is a deterministic, stateful `float64` algebraic and relational coprocessor built on Clifford Algebra (`Cl(128,0)` + `Cl(2,0)` rotors) and **Sherman-Morrison Recursive Least Squares** associative memory.

Instead of forcing an LLM to burn hundreds of Chain-of-Thought tokens on exact math, state tracking, or contradiction detection, CGRM splits the work:
- **LLM (semantic compiler):** Translates natural language into a compact 4-primitive JSON contract (`assert`, `query`, `eval`, `state`).
- **CGRM (deterministic verifier):** Executes exact `float64` arithmetic/Clifford ASTs, updates episodic memory in `<1 ms`, blocks contradictions against both session state and the crystallized ConceptNet ontology, and supports **byte-exact replay verification** (`state(verify)`).

---

## Architecture & Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `src/cgrm/schema.py` | Canonical Pydantic v2 contract (`assert`, `query`, `eval`, `state`) + self-correcting `CGRMError` hints (`difflib` & AST op hints). |
| `src/cgrm/cgrm.gbnf` | 1:1 GBNF grammar mirror for zero-syntax-error constrained decoding in `llama.cpp` (bundled in the Python wheel). |
| `src/cgrm/model.py` | `Cl(128,0)` crystallized vault, `SO(128)` rotors, `float64` Sherman-Morrison RLS (`W_fast_64`, `P_inv_64`), crystallized antonym guardrails, and byte-exact `verify_replay()`. |
| `src/cgrm/engine.py` | Transport-agnostic command dispatcher (`execute_json` / `execute`) with exact `float64` AST evaluator (`add`/`sub`/`mul`/`div`/`pow`, logic, `dot`/`wedge`/`geo`/`rev`/`inv`). |
| `src/cgrm/mcp_server.py` | Official MCP `stdio` server exposing `cgrm_assert`, `cgrm_query`, `cgrm_eval`, and `cgrm_state`. |
| `src/cgrm/hybrid.py` | Local LLM + CGRM interactive CLI (OpenAI-compatible endpoint, self-correction loop, arithmetic identity verifier). |
| `cgrm-rs/` | Native Rust (`f64`) standalone binary (`cgrm.exe`, ~1.0 MB, zero Python/PyTorch runtime) with full MCP `stdio` server and Boros-style replay verification. |
| `scripts/` | ConceptNet 5.7 crystallization (`run_crystallization.py`) and pickle-free Rust checkpoint exporter (`export_to_rust.py`). |
| `benchmarks/` | Multi-model, local GPU, stress, and Sherman-Morrison memory benchmark suites. |
| `docs/` | Public portfolio landing, interactive in-browser `Float64Array` Verifier Lab, and high-DPI benchmark assets. |
| `tests/` | 54 deterministic unit, guardrail, replay, and MCP integration tests. |

### Native Rust Core (`cgrm-rs/`) vs. Python + PyTorch (43,954-node vault)

| Metric | Python + PyTorch | Native Rust (`cgrm.exe`) | Speedup / Reduction |
| :--- | :---: | :---: | :---: |
| **Runtime footprint** | ~2.5 GB (Python + PyTorch) | **1.01 MB** standalone binary | **~2,400× smaller** |
| **Checkpoint load (43,954 nodes)** | 3,074.5 ms | **82.8 ms** | **37.1× faster** |
| **Clifford `dot(agua, fuego)`** | 0.274 ms | **0.0043 ms** (4.3 µs) | **63.7× faster** |
| **AST `10¹²` cancellation (`err=4.4e-16`)** | 0.061 ms | **0.0033 ms** (3.3 µs) | **18.5× faster** |
| **Session `state(clear)`** | 73.1 ms | **0.0327 ms** (32.7 µs) | **2,235× faster** |
| **Sherman-Morrison 20-fact recall** | 20 / 20 (`cos=1.0000`) | **20 / 20 (`cos=1.0000`)** | Identical IEEE-754 `f64` |

```bash
# Export once from PyTorch checkpoint, then build & run native Rust binary
python scripts/export_to_rust.py
cd cgrm-rs && cargo test && cargo build --release
./target/release/cgrm bench   # benchmark on 43,954 nodes
./target/release/cgrm mcp     # native MCP stdio server (zero Python)
```

---

## Benchmark Highlights (Multi-Model: Local + Cloud via OpenCode)

Tested on the 43,954-node Spanish ConceptNet checkpoint (`dim=128`, 10 rotors). Full interactive dashboard in [`docs/index.html`](docs/index.html).

![CGRM Multi-Model Benchmark Overview](docs/assets/benchmarks-overview.png)

| Model | Mode | Accuracy | Tokens (`out+think`) | Total Time | CGRM Time | Token Savings / Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-v4.1-flash`** (OpenCode) | Without harness | 3 / 6 (50%) | 4,943 | 30.60 s | — | — |
| **`deepseek-v4.1-flash`** (OpenCode) | **With CGRM** | **6 / 6 (100%)** | **1,216** | **12.74 s** | **243.9 ms** | **-75.4% tokens · 2.40×** |
| **`mimo-v2.6-flash`** (OpenCode) | Without harness | 4 / 6 (67%) | 6,084 | 121.65 s | — | — |
| **`mimo-v2.6-flash`** (OpenCode) | **With CGRM** | **6 / 6 (100%)** | **2,837** | **77.98 s** | **292.7 ms** | **-53.4% tokens · 1.56×** |
| **`qwen3.5-9b-generic-gpu`** (Local) | Without harness | 1 / 8 (12.5%) | 3,180 | 137.89 s | — | — |
| **`qwen3.5-9b-generic-gpu`** (Local) | **With CGRM** | **7 / 8 (87.5%)** | **1,967** | **134.84 s** | **326.2 ms** | **-38.1% tokens · 1.02×** |

- **Associative memory (20 dynamic Spanish facts):** Sherman-Morrison `float64`: **20/20 (100%)** exact recall (`avg_cos = 1.0000`, `1.84 ms` warm query) vs. Legacy `W_fast` `float32`: `6/20 (30%)`.
- **Precision & Integrity:** `err = 4.44e-16` on `10¹²` cancellation (`(999983*999979 - 999981²) + 1/7`), `0` LLM tokens to reject off-by-1 arithmetic tricks, and Boros-style `state(verify)` catches a 1-bit flip in `W_fast_64`.

### Extended Benchmarks: Cl(0,0,1) Error Theory & 64-Round SHA-256 in O(1) Tokens

- **Multi-Variable Error Theory (`Cl(0,0,1)` Dual Numbers + `sqrt`/`sin`/`cos`/`exp`/`log`):**
  - `deepseek-v4.1-flash`: Solo `4/4` (rounded, `11,450` tok, `65.23 s`) → **With CGRM:** **`4/4` (16-digit `f64`, `0` retries, `3,479` tok, `-69.6%` tokens, CGRM `1.45 ms`)**.
  - `mimo-v2.6-flash`: Solo `4/4` (rounded, `7,894` tok, `147.21 s`) → **With CGRM:** **`4/4` (16-digit `f64`, `4,605` tok, `-41.7%` tokens, CGRM `1.68 ms`)**.
- **Protocol Optimization Progression — Real FIPS 180-4 `SHA-256("abc")` (`ba7816bf...f20015ad`):**

| Protocol Stage | `deepseek-v4.1-flash` | `mimo-v2.6-flash` | CGRM Kernel |
| :--- | :--- | :--- | :---: |
| **1. Unassisted LLM** | Round 1 & 2: **FAIL** (Timeout `90 s`) | Round 1 & 2: **FAIL** (Timeout `90 s`) | — |
| **2. Nested JSON AST** | Round 1: OK (`24,326` tok, `113.7 s`, 2 retries) | Round 1: **FAIL** (unbalanced JSON) | `2.28 ms` (1 rd) |
| **3. Flat JSON + `eval(bind)`** | R1: OK (`2,081` tok, `-91.4%`) · R2: OK (`2,976` tok) | R1: OK (`1,313` tok, 0 retries) · R2: FAIL (reg shift) | `0.86 ms` (1 rd) |
| **4. Compact DSL + `repeat: 64`** | **2 rds:** OK (`1,547` tok, `10.7 s`) · **64 rds:** **EXACT** (`3,874` tok, 0 retries) | **2 rds:** OK (`1,161` tok, 0 retries) · **64 rds:** **EXACT** (`1,151` tok, O(1)!) | **`11.05–11.23 ms`** *(all 64 rounds)* |

### Epistemic Guardrails & Byte-Exact Replay Verification

![CGRM Epistemic Guardrails and Boros-Style Replay](docs/assets/guardrails-replay.png)

<details>
<summary><strong>Per-Case Audit Table (20 Executions across 3 Models)</strong></summary>

![CGRM Per-Case Benchmark Breakdown](docs/assets/benchmarks-cases.png)

</details>

---

## Installation & Distribution

### Option A — Python Package (`pip` / Wheel)
```bash
# Install from source (editable) or from a release wheel
pip install .
# Or install directly from a downloaded release wheel:
# pip install cgrm-1.0.0-py3-none-any.whl
```
Installed CLI entrypoints:
- `cgrm-mcp` — Official MCP `stdio` server
- `cgrm-hybrid` — Local LLM + CGRM interactive CLI

### Option B — Native Rust Binary (Zero Python / ~1.0 MB)
Download the prebuilt release archive from [GitHub Releases](https://github.com/JXUE0/CGRM/releases) or install via Cargo:
```bash
cargo install --path cgrm-rs
cgrm mcp     # Native MCP stdio server
cgrm bench   # Run float64 microbenchmarks
```

### Run the Test Suites
```bash
pytest tests/ -v
cargo test --manifest-path cgrm-rs/Cargo.toml
```

### Connect as an MCP Server (`stdio`)
Add to your MCP client configuration (Claude Desktop, Cursor, Atomic Chat, etc.):
```json
{
  "mcpServers": {
    "cgrm": {
      "command": "cgrm-mcp",
      "env": {
        "CGRM_WEIGHTS_PATH": ""
      }
    }
  }
}
```
Or point `"command"` directly to the native Rust binary (`cgrm` / `cgrm.exe`) with `"args": ["mcp"]`. Set `CGRM_WEIGHTS_PATH` to your `cgrm_brain_weights.pt` (or leave `""` for an empty vault).

### Reproduce Benchmarks
```bash
python benchmarks/benchmark_cgrm.py
python benchmarks/benchmark_qwen_vs_cgrm.py
python benchmarks/benchmark_stress.py
```

---

## Security, Governance & License

- **License:** [MIT License](LICENSE)
- **Security Policy:** [SECURITY.md](SECURITY.md)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
