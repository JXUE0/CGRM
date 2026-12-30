<p align="left">
  <img src="docs/assets/cgrm-logo.svg" alt="CGRM Core Logo" width="56" height="56" align="left" style="margin-right: 14px;" />
</p>

# CGRM — Deterministic Scientific Verifier for LLMs

[![Live Arena](https://img.shields.io/badge/Live%20Arena-cgrm.xuestudios.com-0F5C5C?style=flat-square)](https://cgrm.xuestudios.com/#arena)
[![Release v1.2.0](https://img.shields.io/badge/Release-v1.2.0-0F5C5C?style=flat-square)](https://github.com/JXUE0/CGRM/releases/tag/v1.2.0)
[![Rust cgrm-rs](https://img.shields.io/badge/Rust-cgrm.exe%203.3%20MB-B43E2F?style=flat-square)](cgrm-rs/Cargo.toml)
[![HF LoRA](https://img.shields.io/badge/HF%20LoRA-CGRM--Sci--LoRA-0F5C5C?style=flat-square)](https://huggingface.co/XueStudios/CGRM-Sci-LoRA)
[![HF Space](https://img.shields.io/badge/HF%20Space-CGRM--Verifier-0F5C5C?style=flat-square)](https://huggingface.co/spaces/XueStudios/CGRM-Verifier)
[![License: MIT](https://img.shields.io/badge/License-MIT-12151C?style=flat-square)](LICENSE)

> **Ecosystem:** [cgrm.xuestudios.com](https://cgrm.xuestudios.com/) · [Live Cloud Arena](https://cgrm.xuestudios.com/#arena) · [CGRM-Lab (Pure-Rust Desktop UI)](https://github.com/JXUE0/CGRM-Lab) · [CGRM-Sci-LoRA (3B Adapter)](https://huggingface.co/XueStudios/CGRM-Sci-LoRA) · [CGRM-Canvas (Math Image Synthesis)](https://github.com/JXUE0/CGRM-Canvas)

**LLMs are great at intuition and language, but terrible at exact math and physics.** They mix up units, hallucinate uncertainty propagation, and burn thousands of tokens guessing arithmetic.

**CGRM** fixes this by splitting the work:
- **The LLM** translates a user's question into compact JSON commands (`assert` + `eval`).
- **CGRM** executes the calculation deterministically in IEEE-754 `float64` in **< 1 ms**, checks SI units and physical bounds, and returns the exact verified result (or a self-correcting error).

No Python or PyTorch required at runtime — the entire headless verifier, scientific constants, periodic table, MCP server, and Rust library crate ship inside **`cgrm-rs`** (`cgrm.exe`). For the standalone native desktop chat & telemetry UI, see **[`JXUE0/CGRM-Lab`](https://github.com/JXUE0/CGRM-Lab)**.

---

## Quickstart (Pick 1 of 3 Ways)

### 1. Headless Backpack Proxy (`cgrm proxy`)
Point any OpenAI-compatible chat client (or use **[`CGRM-Lab`](https://github.com/JXUE0/CGRM-Lab)**) at `http://127.0.0.1:8765/v1` while `cgrm` forwards to your local LLM (Foundry Local on `:1337` or Ollama on `:11434`):

```bash
cgrm proxy --upstream http://127.0.0.1:1337/v1 --port 8765
```

### 2. Agent Skill / One-Shot CLI (Zero Servers, Zero MCP)
Install the bundled Agent Skill ([`skills/cgrm-verifier/SKILL.md`](skills/cgrm-verifier/SKILL.md)) so any coding/chat agent can verify calculations in a single CLI call:

```bash
cgrm exec '[{"op":"assert","s":"L","r":"len","o":145,"err":0.4,"unit":"cm"},{"op":"eval","code":"2*pi*sqrt(L/g_0)"}]'
# -> value: 2.416036726 s, err_rss: ±0.003332 s, unit: "s" (in 0.09 ms)
```

### 3. Try in Your Browser
Test side-by-side (**Unassisted LLM vs. Same LLM + CGRM**) on Cloudflare Workers AI at **[cgrm.xuestudios.com/#arena](https://cgrm.xuestudios.com/#arena)**.

---

## What CGRM Verifies

| Capability | Example | What CGRM Guarantees |
| :--- | :--- | :--- |
| **SI Dimensional Analysis** | `L = 145 cm`, `2*pi*sqrt(L/g_0)` → **`s`** | Converts prefixes/units (`cm`, `nm`, `degC → K`, `eV → J`) and blocks `m + s` or `exp(m)` with `ERR_DIMENSION_MISMATCH`. |
| **Exact Error Propagation** | `L = 145 ± 0.4 cm` | Single-pass `Cl(0,0,1)` dual automatic differentiation returns exact `partials`, `err_rss`, `err_max`, and `error_budget`. |
| **CODATA 2022 Constants** | `h_planck * c_0 / lam` | 17 built-in SI constants (`c_0`, `h_planck`, `R_gas`, `k_B`, `G_grav`, `g_0`, `N_A`, `e_charge`, ...) with official uncertainties. |
| **IUPAC Periodic Table** | `sqrt(3 * R_gas * T / molar_mass(N2))` | All 118 elements built-in; parses nested formulas like `molar_mass("Ca(OH)2")` into SI `kg/mol`. |
| **Physical Guardrails** | `T = -300 degC` | Rejects impossible states (`T < 0 K`) with `ERR_PHYSICAL_BOUND` before computation. |
| **Dual Solvers & Calculus** | `solve(x - 0.2*sin(x) - 1, x, 1)` | Exact-derivative Newton-Raphson `solve()` and 16-point composite Gauss-Legendre `integrate()` (`< 1e-13` error). |
| **32-Bit Bitwise & Loops** | `rotr32`, `add_mod32`, `repeat: 64` | Executes full 64-round FIPS 180-4 `SHA-256("abc")` bit-for-bit in `11.1 ms` with $O(1)$ LLM tokens. |

---

## Benchmark Summary

![CGRM Multi-Model Benchmark Overview](docs/assets/benchmarks-overview.png)

| Model | Unassisted Accuracy | **With CGRM** | Token Savings | CGRM Kernel Time |
| :--- | :---: | :---: | :---: | :---: |
| **`deepseek-v4.1-flash`** | 50% (3/6) | **100% (6/6)** | **-75.4% tokens** | `243.9 ms` total |
| **`mimo-v2.6-flash`** | 67% (4/6) | **100% (6/6)** | **-53.4% tokens** | `292.7 ms` total |
| **`qwen3.5-9b` (Local)** | 12.5% (1/8) | **87.5% (7/8)** | **-38.1% tokens** | `326.2 ms` total |

- **64-Round `SHA-256("abc")`:** Unassisted LLMs time out at `90 s`; with CGRM's compact DSL + `repeat: 64`, both DeepSeek (`3,874` tok) and MiMo (`1,151` tok) produce the exact hash `ba7816bf...f20015ad` in **`11.1 ms`**.
- **3B Local Scientific LoRA ([`XueStudios/CGRM-Sci-LoRA`](https://huggingface.co/XueStudios/CGRM-Sci-LoRA)):** On 22 stratified unseen SI/CODATA/IUPAC/solver cases on an AMD RX 7800 XT, `Qwen2.5-3B-Instruct` jumped from **`0.0%` → `80.0%` exact `float64`** (`100%` valid `<cgrm>` JSON, `90%` exact SI units, `0` false triggers on passive chat).

---

## Deep Dive & Advanced Usage

<details>
<summary><strong>1. Transparent Backpack Proxy (<code>cgrm proxy</code>) & MCP Server (<code>cgrm mcp</code>)</strong></summary>

- **Backpack Proxy (OpenAI-compatible):** sits on `127.0.0.1:8765/v1` in front of Ollama/Foundry Local. Normal chat passes straight through with **0 extra tokens**; scientific/math prompts automatically activate `<cgrm>...</cgrm>` in-memory verification.
  ```bash
  cgrm proxy --upstream http://127.0.0.1:1337/v1 --port 8765
  ```
- **MCP `stdio` Server (for Claude Desktop / Cursor):**
  ```bash
  cgrm init claude   # prints ready-to-paste mcpServers JSON
  ```

</details>

<details>
<summary><strong>2. Python Package & Tests (77 Python + 9 Rust tests)</strong></summary>

```bash
# Python package
pip install .
pytest tests/ -q

# Native Rust binary
cd cgrm-rs && cargo test && cargo build --release
```

</details>

<details>
<summary><strong>3. Associative Memory, Epistemic Guardrails & Replay Integrity</strong></summary>

CGRM also includes a `float64` **Sherman-Morrison RLS** associative memory (`20/20` exact recall, `cos = 1.0000`), Clifford `Cl(128,0)` relational rotors, crystallized antonym blocking, and Boros-style byte-exact `SHA-256` replay verification (`state(verify)`).

![CGRM Epistemic Guardrails and Boros-Style Replay](docs/assets/guardrails-replay.png)

</details>

<details>
<summary><strong>4. Repository Layout</strong></summary>

| Path | Description |
| :--- | :--- |
| `cgrm-rs/` | Native Rust library crate (`cgrm`) and headless CLI binary (`exec`, `proxy`, `mcp`, `init`, `bench`). |
| `src/cgrm/` | Python reference implementation (`science.py`, `dual.py`, `dsl.py`, `engine.py`, `schema.py`, `model.py`, `mcp_server.py`). |
| `skills/cgrm-verifier/` | Ready-to-install Agent Skill (`SKILL.md`). |
| `docs/` & `worker/` | Public landing page, in-browser verifier, and Cloudflare Workers AI Live Arena. |
| `benchmarks/` & `tests/` | Reproducible benchmark suites and 86 automated tests (`77` Python + `9` Rust). |

</details>

---

## License & Governance

[MIT License](LICENSE) · [Security Policy](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)
