# CGRM Stateful Coprocessor & MCP Server — Design Document

**Date:** 2026-12-21  
**Status:** Draft (Pending Approval)  
**Environment:** `C:\Users\Jxue\Documents\CGRM` · Python 3.12.10 (`C:\Users\Jxue\Documents\my_venv`, PyTorch 2.9.1+ROCm)

---

## 1. Intent & Why

CGRM currently attempts to act as a standalone conversational model (`Broca > ...` templates in `cgrm_model.py`). Without LLM pretraining, it lacks fluent language and world knowledge, while LLMs burn hundreds of tokens doing inexact reasoning that a geometric/algebraic engine solves deterministically in microseconds.

This design refactors CGRM into a **transport-agnostic, stateful coprocessor** with a minimal 4-primitive contract (`assert`, `query`, `eval`, `state`) and deterministic self-correcting errors (Rattle/AnTT pattern):
- **Now (Phase 1 & 2):** Freeze the canonical contract (`cgrm_schema.py` + `cgrm.gbnf`), decouple the core engine (`cgrm_engine.py`) with `float64` Sherman-Morrison associative memory and exact AST/Clifford evaluation, and expose it as an **MCP server** (`cgrm_mcp_server.py`) to validate the contract with any frontier or local LLM.
- **Later (Phase 3):** Reuse the exact same `cgrm_engine.py` and `cgrm.gbnf` directly in-process with a small local GGUF model (`llama-cpp-python`), with zero contract rewrite.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Canonical Contract (`cgrm_schema.py` + `cgrm.gbnf`):** Single Pydantic v2 discriminated union (`AssertCmd`, `QueryCmd`, `EvalCmd`, `StateCmd`) plus an exact GBNF mirror. Support Spanish entities (accents, `ñ`, multi-word concepts with spaces or underscores) and numeric scalar values in `assert`.
2. **Self-Correcting Errors:** Every validation, domain, or contradiction failure returns a structured `CGRMError` with a single-line LLM string (`CODE: message | HINT: ...`) using fuzzy suggestions (`difflib`) over active entities and variables.
3. **Decoupled `float64` Core (`cgrm_engine.py` + `cgrm_model.py`):**
   - Clean up `cgrm_model.py` (remove duplicate method definitions at lines 788–802) while preserving backwards compatibility with `cgrm_brain_weights.pt`, `app_inference.py`, and `cgrm_hybrid.py`.
   - Upgrade dynamic associative memory to `float64` **Sherman-Morrison** Recursive Least Squares (`W_fast_64` + inverse covariance `P_inv_64`) with bivector contradiction detection.
   - Support full `float64` recursive AST evaluation (`eval`): scalar arithmetic (`add`/`sub` via `Cl(2,0)` rotors, `mul`, `div`, `pow`, `neg`, `abs`), boolean/comparison ops (`and`, `or`, `not`, `eq`, `lt`, `gt`), and Clifford vector ops (`dot`, `wedge`, `geo`, `rev`, `inv`) over `R^128` concept vectors.
4. **MCP Server (`cgrm_mcp_server.py`):** Standard `stdio` MCP server using the official `mcp` Python SDK (`FastMCP`), exposing 4 clean tools backed by the shared Pydantic schema and `CGRMEngine`.
5. **Verification:** Automated `pytest` suite covering schema validation, Spanish accent/multi-word normalization, Sherman-Morrison exact recall & contradiction blocking, `float64` AST & Clifford evaluation, and MCP tool execution.

### Non-Goals
- Installing or compiling `llama-cpp-python` for AMD ROCm or downloading GGUF models.
- Fine-tuning a LoRA semantic compiler.
- Refactoring `cgrm_hybrid.py`'s HTTP loop against `localhost:1337` (kept working as-is).

### Anti-Goals
- Returning raw Python tracebacks or unstructured error strings to the LLM.
- Breaking or overwriting `cgrm_brain_weights.pt` on disk unexpectedly.
- Allowing the LLM to guess arithmetic results or hallucinate unknown entities without an explicit `ERR_UNKNOWN_ENTITY` hint.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Decoupled Core + Schema/GBNF + MCP Server** | Refactor core to structured `float64` API, freeze Pydantic + GBNF contract, expose via `FastMCP`. | Validates the contract immediately with strong LLMs; zero ROCm native build risk; `cgrm.gbnf` is ready for Phase 3. | **Selected** |
| **B. Schema + Refactor `cgrm_hybrid.py` (`localhost:1337`)** | Keep local HTTP client, replace free JSON parser with strict contract + retry loop. | Tightly coupled to one local HTTP server; delays standard MCP interoperability. | Rejected |
| **C. All-in-one (MCP + `llama-cpp-python` + GGUF)** | Build MCP and local constrained decoding simultaneously. | High risk of ROCm compilation issues before the contract itself is validated. | Rejected |

---

## 4. Architecture & Component Design

```
                 ┌──────────────────────────┐
                 │  External / Frontier LLM │
                 │     (MCP over stdio)     │
                 └────────────┬─────────────┘
                              │
                   cgrm_mcp_server.py (FastMCP)
                   (4 tools: assert/query/eval/state)
                              │
                              ▼
┌─────────────────┐   ┌──────────────────────────┐
│ Future Local LLM│──▶│     cgrm_schema.py       │◄── mirrored by cgrm.gbnf
│ (llama.cpp+GBNF)│   │ Pydantic v2 + CGRMError  │
└─────────────────┘   └────────────┬─────────────┘
                                   │ validated CGRMCommand
                                   ▼
                      ┌──────────────────────────┐
                      │     cgrm_engine.py       │
                      │  CGRMEngine (stateless   │
                      │  dispatcher over model)  │
                      └────────────┬─────────────┘
                                   │
                                   ▼
                      ┌──────────────────────────┐
                      │     cgrm_model.py        │
                      │  CGRMCompleteModel       │
                      │  - vault (ConceptNet)    │
                      │  - rotors SO(128)        │
                      │  - axioms_index          │
                      │  - W_fast_64 + P_inv_64  │
                      │    (Sherman-Morrison)    │
                      │  - scalar_store (float64)│
                      └──────────────────────────┘
```

### 4.1 Canonical Schema (`cgrm_schema.py`) & Grammar (`cgrm.gbnf`)

- **Identifiers (Spanish-friendly):**
  - Entity/relation identifiers allow Unicode letters (including Spanish accents `áéíóúüñ`), digits (not leading), underscores, spaces, and hyphens, length 1–64, stripped of leading/trailing whitespace: `^[^\W\d_][\w\s-]{0,63}$` (with `re.UNICODE`).
  - `VarNode.name` uses the same rule (or standard variable names) so Spanish variable names like `velocidad`, `ángulo_0` work seamlessly.
- **Error Model (`CGRMError`):**
  - Codes: `"ERR_SYNTAX" | "ERR_UNKNOWN_ENTITY" | "ERR_INVALID_OP" | "ERR_DOMAIN" | "ERR_CONTRADICTION"`.
  - `to_llm_str()` returns `"{code}: {message} | HINT: {hint}"` (or without `| HINT:` if `None`).
- **4 Primitives (`CGRMCommand`, discriminated by `op`):**
  1. `AssertCmd`: `op="assert"`, `s: Identifier`, `r: Identifier`, `o: Identifier | float`, `w: float = 1.0` (`0.0 <= w <= 1.0`).
     - **Canonical normalization (our call):** All identifiers are stripped, lowercased, whitespace-collapsed, and resolved via `resolve_word` (accent-insensitive) *before* creating any new `vault` entry, so `"oxigeno"` always maps to `"oxígeno"` without duplicating keys.
     - When `o` is a `float` (or `int` coerced to `float`), binds scalar variable `s` in `scalar_store[s] = (r, float(o))` (exact `float64`). Re-asserting a numeric value for `s` **overwrites** the previous scalar value (variable assignment semantics, no contradiction error).
     - When `o` is an `Identifier`, asserts relational triple `(s, r, o)` with confidence `w` into `axioms_index` and `W_fast_64` (Sherman-Morrison).
  2. `QueryCmd`: `op="query"`, `s: QueryTerm`, `r: QueryTerm`, `o: QueryTerm`, `top_k: int = 3` (`1 <= top_k <= 10`).
     - `QueryTerm` is `"?"` or `Identifier`. Must contain **1 or 2** wildcards `"?"` (0 wildcards or all-3 `"?"` return `ERR_DOMAIN`, with hint to use `state(list_entities)`).
     - Single-wildcard queries (`o="?"`, `s="?"`, or `r="?"`) combine `axioms_index`/`scalar_store`, `W_fast_64` recall, and Clifford rotors. Double-wildcard queries (e.g. `s="agua", r="?", o="?"`) return top-k matching `(s, r, o)` triples from `axioms_index` and `scalar_store`.
     - Non-`"?"` terms `s` and `o` must resolve in `vault`, `scalar_store`, or `axioms_index` (accent-insensitive); unknown terms return `ERR_UNKNOWN_ENTITY` with up to 3 `difflib` matches.
     - Non-`"?"` relation `r` must match `OPERATORS`, any relation in `axioms_index`, or any stored scalar relation in `scalar_store`, else `ERR_UNKNOWN_ENTITY` with closest relation hints.
  3. `EvalCmd`: `op="eval"`, `expr: ASTExpr`.
     - `ASTExpr`: `ConstNode(t="num", v: float)`, `VarNode(t="var", name: Identifier)`, `UnaryNode(t="un", op: "neg"|"not"|"abs"|"inv"|"rev", a: ASTExpr)`, `BinaryNode(t="bin", op: "add"|"sub"|"mul"|"div"|"pow"|"geo"|"wedge"|"dot"|"and"|"or"|"eq"|"lt"|"gt", a: ASTExpr, b: ASTExpr)`.
     - Every `VarNode.name` must resolve to either `scalar_store` or `vault` (otherwise `ERR_UNKNOWN_ENTITY` with `difflib` hints).
     - **Variable precedence (our call):** Operator-aware lookup — Clifford vector ops (`dot`, `wedge`, `geo`) resolve `VarNode` from `vault`; scalar/logic ops resolve from `scalar_store` first (so asserting `velocidad = 9.81` works in `mul(velocidad, 2)` even though `"velocidad"` also exists in ConceptNet `vault`), falling back to `vault` only for vector-compatible ops (`add`, `sub`, `mul` by scalar, `neg`, `abs`, `inv`, `rev`).
  4. `StateCmd`: `op="state"`, `action: "list_entities" | "clear" | "stats"`.
- **`cgrm.gbnf`:**
  - Mirrors `CGRMCommand` 1:1, including `o` accepting either `ident-str` or `number` in `assert-cmd`, and UTF-8 Spanish letters in `ident-str`.

### 4.2 `cgrm_model.py` Upgrades (Backwards-Compatible)

1. **Bugfix:** Remove duplicate method definitions `_invalidate_cache`, `resolve_word`, and `vec` at lines 788–802.
2. **Sherman-Morrison Associative Memory (`float64`):**
   - Add `W_fast_64: torch.Tensor` (`(dim, dim)`, `torch.float64`, initialized to zeros) and `P_inv_64: torch.Tensor` (`(dim, dim)`, `torch.float64`, initialized to `(1.0 / reg) * eye(dim)` with `reg = 1e-4`).
   - Add `scalar_store: dict[str, float]` and `dynamic_triples: list[tuple[str, str, str, float]]`.
   - Relation-aware key construction in `float64`:
     - If `r` is in `self.rotors`, `key = normalize(R_r @ u_s)` (or `causal_key(u_s)` for `"Causes"` / chain compatibility); for custom relations, deterministic normalized `force_vec(f"rel:{r}")` bound via Hadamard with `u_s` and passed through `_causal_key`.
   - **Sherman-Morrison rank-1 RLS update** for weighted pair $(\phi, y, w)$ with $\phi_w = \sqrt{w}\,\phi$:
     $$k = \frac{P \phi_w}{1 + \phi_w^T P \phi_w}, \qquad W \leftarrow W + \sqrt{w}(y - W\phi)\, k^T, \qquad P \leftarrow P - k (\phi_w^T P)$$
     This eliminates cross-talk between non-orthogonal keys and gives exact least-squares recall in `float64` without retraining.
   - **Contradiction check (our call):** Applies only to dynamic `W_fast_64` (never pre-loaded ConceptNet `axioms_index`) and only to single-valued/functional relations (all relations *except* multi-valued relations `{"HasProperty", "RelatedTo", "UsedFor", "CapableOf", "PartOf", "SimilarTo"}`). Before updating `W_fast_64`, if `||W_fast_64 @ phi|| > 0.70` and decoded existing target `prev != o` with similarity `> 0.75` and bivector tension `||v_prev ∧ v_new|| / sqrt(2) > 0.55`, reject with `ERR_CONTRADICTION` naming the conflicting active law. Multi-valued relations append freely to `axioms_index` without false contradiction blocks.
   - **Checkpoint compatibility:** `load_brain` loads existing `cgrm_brain_weights.pt` seamlessly (preserving `vault`, `rotors`, `axioms_index`, `W_fast`). `save_brain` continues saving the existing keys plus optional `W_fast_64`, `P_inv_64`, `scalar_store`.
   - `clear_dynamic_memory()` resets `W_fast_64`, `P_inv_64`, `W_fast`, `scalar_store`, removes session-added triples from `axioms_index`, and evicts ad-hoc session entities tracked in `_session_vault_keys` from `self.vault` (rebuilding the cache so `state(clear)` restores the exact crystallized baseline).

### 4.3 Execution Engine (`cgrm_engine.py`)

`CGRMEngine(model: CGRMCompleteModel)` exposes:
- `execute_json(raw_json: str) -> dict` — validates via `validate_command`, then dispatches.
- `execute(cmd: CGRMCommand) -> dict` — runs a validated command and returns a JSON-serializable dict (`{"ok": True, ...}` or `{"ok": False, "error": err.to_llm_str(), "code": err.code}`).

Operation semantics:
- **`assert`:**
  - Numeric `o`: stores `scalar_store[normalized_s] = float(o)`, returns `{"ok": True, "kind": "scalar", "entity": normalized_s, "relation": r, "value": float(o)}`.
  - Entity `o`: ensures vectors via `force_vec`, runs contradiction check + Sherman-Morrison update + records in `axioms_index` and `dynamic_triples`. Returns latency, `flops`, and stored triple.
- **`query`:**
  - Resolves non-`"?"` terms (accent-insensitive).
  - Combines three ranked sources (deduplicated, sorted by score desc, truncated to `top_k`):
    1. Exact `axioms_index` / `scalar_store` matches (score `1.0`, source `"axiom"` / `"scalar"`).
    2. `W_fast_64` Sherman-Morrison recall (when `o == "?"` and `s, r` known; returns decoded concept if norm > 0.50 and sim > 0.60, source `"sherman_morrison"`).
    3. Clifford rotor projection `R_r @ u_s` (when `o == "?"` and `r` in `rotors`) or inverse rotor `R_r.T @ u_o` (when `s == "?"` and `r` in `rotors`) or best matching rotor (when `r == "?"` and `s, o` known) in `float64` (source `"rotor"`).
- **`eval`:**
  - Evaluates `ASTExpr` recursively in `torch.float64`.
  - Value representation during evaluation: either `float` (scalar), `bool` (logical), or `torch.Tensor` (`(dim,)` `float64` vector from `vault`).
  - Operator rules:
    - `add`, `sub`: scalars use `Cl(2,0)` rotor composition (`_rotor_add_sub` in `float64`); vectors support elementwise vector addition/subtraction.
    - `mul`, `div`, `pow`: scalars (raises `ERR_DOMAIN` on div-by-zero or non-finite result); `mul` also supports scalar × vector.
    - `neg`, `abs`: scalar or vector (vector `abs` returns L2 norm `float`).
    - `not`, `and`, `or`: boolean/truthy scalars.
    - `eq`, `lt`, `gt`: scalars (`eq` uses `math.isclose(..., rel_tol=1e-9, abs_tol=1e-12)` for `float64` stability).
    - `dot`: requires two vectors → returns scalar $u \cdot v \in \mathbb{R}$.
    - `wedge`: requires two vectors → returns bivector magnitude $\|u \wedge v\| = \frac{1}{\sqrt{2}} \|u v^T - v u^T\|_F \in [0, 1]$ (for unit vectors, equals $\sin\theta$).
    - `geo`: requires two vectors → internally produces a `Multivector(scalar: float, bivector: torch.Tensor, reversed: bool)` where `bivector = 0.5 * (u⊗v - v⊗u)` in `float64`. Serializes at top level as `{"kind": "multivector", "scalar": ..., "bivector_norm": ..., "angle_deg": ..., "reversed": bool}` (cannot be nested inside scalar arithmetic; returns `ERR_DOMAIN`).
    - `rev`: reversion in `Cl(n, 0)` (identity on Grade-0 scalars and Grade-1 vectors; negates Grade-2 `bivector` and toggles `reversed` on a `geo` `Multivector`).
    - `inv`: scalar $1/x$ (`ERR_DOMAIN` if `x == 0`); vector $v / \|v\|^2$ (`ERR_DOMAIN` if `\|v\| == 0`).
    - **Top-level vector output (our call):** When the root `eval` expression evaluates to an `R^128` vector (e.g. `add(agua, fuego)` or `inv(agua)`), serialize as `{"kind": "vector", "norm": float, "top_k": [{"entity": ..., "similarity": ...}, ...]}` (top 3 nearest concepts in `vault`), never dumping 128 raw floats into LLM context.
- **`state`:**
  - `stats`: vault size, rotor count, `scalar_store` count, `dynamic_triples` count, `W_fast_64` Frobenius norm, `dim`.
  - `list_entities`: returns all `scalar_store` keys, all dynamic session entities, and a sample/count of crystallized vault entities (capped so it never floods the LLM context window with 25,000 words).
  - `clear`: calls `model.clear_dynamic_memory()` and confirms reset.

### 4.4 MCP Server (`cgrm_mcp_server.py`)

- Uses `mcp.server.fastmcp.FastMCP("cgrm")` over `stdio`.
- Loads checkpoint from `os.environ.get("CGRM_WEIGHTS_PATH", "cgrm_brain_weights.pt")` (relative to script directory); if the file does not exist, initializes an empty `CGRMCompleteModel(dim=128)` so tests/dev work out of the box.
- Exposes 4 tools (plus concise docstrings tailored for LLMs):
  1. `cgrm_assert(s: str, r: str, o: str | float, w: float = 1.0) -> str`
  2. `cgrm_query(s: str, r: str, o: str, top_k: int = 3) -> str`
  3. `cgrm_eval(expr: dict) -> str`
  4. `cgrm_state(action: Literal["list_entities", "clear", "stats"]) -> str`
- Each tool constructs the JSON payload, routes it through `engine.execute_json(...)`, and returns compact JSON (or the single-line `CGRMError.to_llm_str()` on failure).

---

## 5. Dependencies & Packaging

Install into `C:\Users\Jxue\Documents\my_venv`:
- `pydantic>=2.0`
- `mcp>=1.0`
- `pytest` (dev/verification)

---

## 6. Decisions Left to the Builder

- Exact formatting of `cgrm_mcp_server.py` logging (must log only to `stderr`, never `stdout`, to avoid corrupting MCP `stdio` JSON-RPC).
- Exact test file layout (`tests/test_cgrm_schema.py`, `tests/test_cgrm_engine.py`, `tests/test_cgrm_mcp.py`).
- Whether `cgrm_engine.py` caches a normalized entity lookup set for `difflib` performance over 25k+ vault entries (recommended: check dynamic + scalar entities first, then vault).
