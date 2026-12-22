# CGRM — Clifford Geometric Relational Model (Stateful Verifier Coprocessor)

**CGRM** is a deterministic, stateful `float64` algebraic and relational coprocessor built on Clifford Algebra (`Cl(128,0)` vectors and `SO(128)` rotors) and **Sherman-Morrison Recursive Least Squares** associative memory.

Instead of forcing an LLM to burn hundreds of Chain-of-Thought tokens on exact math, state tracking, or contradiction detection, CGRM splits the work:
- **LLM (semantic compiler):** Translates natural language into a compact 4-primitive JSON contract (`assert`, `query`, `eval`, `state`).
- **CGRM (deterministic verifier):** Executes exact `float64` arithmetic/Clifford ASTs, updates episodic memory in `<1 ms`, blocks contradictions against both session state and the crystallized ConceptNet ontology, and supports **byte-exact replay verification** (`state(verify)`).

---

## Architecture

| File | Responsibility |
| :--- | :--- |
| `cgrm_schema.py` | Canonical Pydantic v2 contract (`assert`, `query`, `eval`, `state`) + self-correcting `CGRMError` hints (`difflib` & AST op hints). |
| `cgrm.gbnf` | 1:1 GBNF grammar mirror for zero-syntax-error constrained decoding in `llama.cpp`. |
| `cgrm_model.py` | `Cl(128,0)` crystallized vault, `SO(128)` rotors, `float64` Sherman-Morrison RLS (`W_fast_64`, `P_inv_64`), crystallized antonym guardrails, and byte-exact `verify_replay()`. |
| `cgrm_engine.py` | Transport-agnostic command dispatcher (`execute_json` / `execute`) with exact `float64` AST evaluator (`add`/`sub`/`mul`/`div`/`pow`, logic, `dot`/`wedge`/`geo`/`rev`/`inv`). |
| `cgrm_mcp_server.py` | Official MCP `stdio` server exposing `cgrm_assert`, `cgrm_query`, `cgrm_eval`, and `cgrm_state`. |
| `cgrm_hybrid.py` | Local LLM + CGRM interactive CLI (OpenAI-compatible endpoint, self-correction loop, arithmetic identity verifier). |
| `run_crystallization.py` | Crystallizes Spanish ConceptNet 5.7 (`conceptnet-assertions-5.7.0.csv.gz`) into `cgrm_brain_weights.pt`. |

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

### Epistemic Guardrails & Byte-Exact Replay Verification

![CGRM Epistemic Guardrails and Boros-Style Replay](docs/assets/guardrails-replay.png)

<details>
<summary><strong>Per-Case Audit Table (20 Executions across 3 Models)</strong></summary>

![CGRM Per-Case Benchmark Breakdown](docs/assets/benchmarks-cases.png)

</details>

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the test suite (63 tests)
```bash
pytest tests/ -v
```

### 3. Connect as an MCP Server (`stdio`)
Add to your MCP client configuration (Claude Desktop, Cursor, Atomic Chat, etc.):
```json
{
  "mcpServers": {
    "cgrm": {
      "command": "python",
      "args": ["path/to/CGRM/cgrm_mcp_server.py"]
    }
  }
}
```
Set `CGRM_WEIGHTS_PATH=""` to run with an empty vault (no checkpoint file required), or point it to your `cgrm_brain_weights.pt`.

### 4. Interactive local LLM + CGRM CLI
```bash
python cgrm_hybrid.py
```

### 5. Reproduce benchmarks
```bash
python benchmark_cgrm.py
python benchmark_qwen_vs_cgrm.py
python benchmark_stress.py
```
