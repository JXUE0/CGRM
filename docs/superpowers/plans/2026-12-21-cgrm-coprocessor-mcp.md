# CGRM Stateful Coprocessor & MCP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor CGRM into a transport-agnostic, stateful `float64` algebraic/relational coprocessor with a canonical 4-primitive contract (`cgrm_schema.py` + `cgrm.gbnf`) and an official `FastMCP` server (`cgrm_mcp_server.py`).

**Architecture:** `cgrm_schema.py` freezes the Pydantic v2 contract (`assert`, `query`, `eval`, `state`) and deterministic `CGRMError` hints, mirrored 1:1 by `cgrm.gbnf`. `cgrm_model.py` gains `float64` Sherman-Morrison Recursive Least Squares (`W_fast_64`, `P_inv_64`) and `scalar_store` while staying backwards-compatible with `cgrm_brain_weights.pt`. `cgrm_engine.py` executes validated commands without Spanish prose coupling, and `cgrm_mcp_server.py` exposes 4 thin MCP tools over `stdio`.

**Tech Stack:** Python 3.12 (`C:\Users\Jxue\Documents\my_venv`), PyTorch 2.9.1+ROCm (`torch.float64` for dynamic math/memory), Pydantic v2 (`>=2.0`), MCP Python SDK (`mcp>=1.0`, `FastMCP`), `pytest`.

**Spec:** [2026-12-21-cgrm-coprocessor-mcp-design.md](file:///c:/Users/Jxue/Documents/CGRM/docs/superpowers/specs/2026-12-21-cgrm-coprocessor-mcp-design.md)

## Global Constraints

- All commands run in `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe` (Windows PowerShell 5.1).
- Never return raw Python tracebacks from `CGRMEngine` or MCP tools; always return structured `CGRMError` / `to_llm_str()`.
- Never write logs to `stdout` in `cgrm_mcp_server.py` (`stdio` JSON-RPC transport); use `stderr` only.
- Never overwrite or corrupt `cgrm_brain_weights.pt` on disk during tests or normal MCP execution.
- Backwards compatibility: existing `cgrm_brain_weights.pt` checkpoints, `app_inference.py`, and `cgrm_hybrid.py` must continue to load/import cleanly.
- No `.git` repo exists in `C:\Users\Jxue\Documents\CGRM`; skip git commit steps unless initialized by user.

## Review Focus

1. **Spanish accent & casing collisions (`oxigeno` vs `oxígeno`):** Asserting or querying `"Oxigeno"` when `"oxígeno"` is in `vault` must resolve to `"oxígeno"` without creating duplicate keys.
2. **Name collision between `scalar_store` and `vault` (`velocidad`):** Asserting `velocidad = 9.81` when `"velocidad"` exists in ConceptNet `vault` must resolve to `9.81` in scalar ops (`mul`) and to the `R^128` vector in Clifford ops (`dot`, `wedge`, `geo`).
3. **Division by zero, non-finite math, and invalid `geo` nesting:** `div(1, 0)`, `inv(0)`, `pow(-1, 0.5)`, or `add(geo(u, v), 1)` must return `ERR_DOMAIN` cleanly without raising uncaught exceptions.
4. **Contradiction vs. multi-valued properties:** Asserting `(perro, HasProperty, fiel)` then `(perro, HasProperty, peludo)` must succeed; asserting `(fuego, Causes, vapor)` then `(fuego, Causes, hielo)` must return `ERR_CONTRADICTION`.
5. **Session isolation on `state(clear)`:** After asserting ad-hoc entities, scalars, and dynamic rules, `state(clear)` must evict all of them so subsequent `query`/`eval` returns `ERR_UNKNOWN_ENTITY` while crystallized `vault` concepts remain intact.

---

### Task 1: Dependencies, Canonical Schema (`cgrm_schema.py`) & Grammar (`cgrm.gbnf`)

**Files:**
- Create: `c:\Users\Jxue\Documents\CGRM\cgrm_schema.py`
- Create: `c:\Users\Jxue\Documents\CGRM\cgrm.gbnf`
- Test: `c:\Users\Jxue\Documents\CGRM\tests\test_cgrm_schema.py`

**Interfaces:**
- Consumes: none (standalone schema + validator).
- Produces:
  - `normalize_identifier(text: str) -> str`
  - `CGRMError(code, message, hint)` with `.to_llm_str() -> str`
  - `ConstNode`, `VarNode`, `UnaryNode`, `BinaryNode`, `ASTExpr`
  - `AssertCmd`, `QueryCmd`, `EvalCmd`, `StateCmd`, `CGRMCommand`
  - `validate_command(raw_json: str, known_entities: set[str], known_relations: set[str], scalar_vars: set[str] | None = None, resolver: Callable[[str], str | None] | None = None) -> CGRMCommand | CGRMError`
  - `get_command_json_schema() -> dict`

- [ ] **Step 1: Install dependencies into `my_venv`**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pip install "pydantic>=2.0" "mcp>=1.0" pytest`
Expected: Packages install cleanly and `python -c "import pydantic, mcp, pytest"` exits 0.

- [ ] **Step 2: Write failing tests in `tests/test_cgrm_schema.py`**

Cover:
- `test_valid_assert_entity_and_spanish`: validates `{"op":"assert","s":"oxígeno","r":"Causes","o":"combustión","w":0.9}` and multi-word `"lenguaje de programación"`.
- `test_valid_assert_scalar`: validates `{"op":"assert","s":"velocidad","r":"value","o":9.81}`.
- `test_query_wildcard_rules`: 1 wildcard (`o="?"`) and 2 wildcards (`r="?", o="?"`) pass; 0 wildcards and 3 wildcards (`"?", "?", "?"`) return `CGRMError(code="ERR_DOMAIN")`.
- `test_query_unknown_entity_and_relation_hints`: unknown entity `"vel"` with `known_entities={"velocidad", "v_0"}` returns `ERR_UNKNOWN_ENTITY` with `"velocidad"` in `hint`; unknown relation returns `ERR_UNKNOWN_ENTITY` with closest relation hint.
- `test_query_accent_insensitive_resolver`: `"oxigeno"` passes when `resolver` maps it to `"oxígeno"`.
- `test_eval_vars_checked_against_entities_and_scalars`: `VarNode` passes if present in `scalar_vars` OR `known_entities`, else `ERR_UNKNOWN_ENTITY`.
- `test_invalid_json_and_invalid_op`: malformed JSON or unknown `op` returns `ERR_SYNTAX` with `to_llm_str()` containing `"ERR_SYNTAX:"`.
- `test_gbnf_exists_and_mirrors_ops`: `cgrm.gbnf` exists and contains `assert-cmd`, `query-cmd`, `eval-cmd`, `state-cmd`, all 5 unary ops, and all 13 binary ops.

- [ ] **Step 3: Run tests to verify they fail**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_schema.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'cgrm_schema'`).

- [ ] **Step 4: Implement `cgrm_schema.py` and `cgrm.gbnf`**

- In `cgrm_schema.py`:
  - `normalize_identifier(text: str) -> str`: strips, collapses internal whitespace to single spaces.
  - `Identifier`: `Annotated[str, BeforeValidator(normalize_identifier), StringConstraints(pattern=r"^[^\W\d_][\w\s-]{0,63}$")]` (Unicode-aware by default in Python 3 `re`).
  - `QueryTerm`: `Annotated[str, BeforeValidator(normalize_identifier), StringConstraints(pattern=r"^(\?|[^\W\d_][\w\s-]{0,63})$")]`.
  - `CGRMError`: codes `"ERR_SYNTAX" | "ERR_UNKNOWN_ENTITY" | "ERR_INVALID_OP" | "ERR_DOMAIN" | "ERR_CONTRADICTION"`, `.to_llm_str()`.
  - `AssertCmd.o: float | Identifier` (note: in Pydantic v2 union order or validator so numeric values stay `float` and strings stay `Identifier`, rejecting booleans).
  - `validate_command(...)`: validates JSON with `TypeAdapter(CGRMCommand)`, then runs semantic checks on `QueryCmd` (1–2 wildcards, entity resolution via `resolver` or `known_entities | scalar_vars`, relation check against `known_relations`) and `EvalCmd` (all `VarNode` names resolve in `scalar_vars | known_entities`).
- In `cgrm.gbnf`: exact GBNF grammar mirroring all 4 commands, `o` accepting `ident-str | number`, Unicode-safe `ident-str`, and all unary/binary AST ops.

- [ ] **Step 5: Run tests to verify they pass**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_schema.py -v`
Expected: All tests in `tests/test_cgrm_schema.py` PASS.

---

### Task 2: `cgrm_model.py` Cleanup & `float64` Sherman-Morrison Associative Memory

**Files:**
- Modify: `c:\Users\Jxue\Documents\CGRM\cgrm_model.py` (remove duplicate methods at lines 788–802; update `CGRMCompleteModel`)
- Test: `c:\Users\Jxue\Documents\CGRM\tests\test_cgrm_model_sm.py`

**Interfaces:**
- Consumes: `CGRMCompleteModel` existing attributes (`dim`, `vault`, `rotors`, `axioms_index`, `W_fast`).
- Produces (on `CGRMCompleteModel`):
  - `MULTI_VALUED_RELATIONS: frozenset[str]` (`{"HasProperty", "RelatedTo", "UsedFor", "CapableOf", "PartOf", "SimilarTo"}`)
  - `self.W_fast_64: torch.Tensor` (`(dim, dim)`, `torch.float64`)
  - `self.P_inv_64: torch.Tensor` (`(dim, dim)`, `torch.float64`)
  - `self.scalar_store: dict[str, tuple[str, float]]` (maps canonical entity -> `(relation, value)`)
  - `self.dynamic_triples: list[tuple[str, str, str, float]]`
  - `self._session_vault_keys: set[str]`
  - `assert_scalar(self, s: str, r: str, value: float) -> dict`
  - `assert_relation_64(self, s: str, r: str, o: str, w: float = 1.0) -> dict` (returns `{"ok": True, ...}` or `{"ok": False, "code": "ERR_CONTRADICTION", ...}`)
  - `recall_64(self, s: str, r: str, top_k: int = 3) -> list[tuple[str, float]]`
  - `clear_dynamic_memory(self) -> None`
  - `known_relations(self) -> set[str]`

- [ ] **Step 1: Write failing tests in `tests/test_cgrm_model_sm.py`**

Cover:
- `test_force_vec_resolves_accents_without_duplicate`: pre-populate `vault["oxígeno"]`; calling `force_vec("oxigeno")` returns the same tensor and does NOT add `"oxigeno"` to `vault` or `_session_vault_keys`.
- `test_sherman_morrison_exact_multi_fact_recall`: assert 5 distinct `(s_i, "Causes", o_i)` triples in `float64`; `recall_64(s_i, "Causes", top_k=1)` returns `(o_i, sim > 0.95)` for all 5 without cross-talk.
- `test_contradiction_blocked_for_causes_allowed_for_has_property`: `(fuego, Causes, vapor)` then `(fuego, Causes, hielo)` returns `ok=False`, `code="ERR_CONTRADICTION"`; `(perro, HasProperty, fiel)` then `(perro, HasProperty, peludo)` both return `ok=True` and both appear in `axioms_index["perro"]`.
- `test_scalar_store_overwrite`: `assert_scalar("velocidad", "value", 10.0)` then `assert_scalar("velocidad", "value", 25.5)` stores `("value", 25.5)` cleanly.
- `test_clear_dynamic_memory_restores_baseline`: baseline vault has `{"agua"}`; assert ad-hoc entity `"criptonita"`, scalar `"masa"`, and triple `("criptonita", "Causes", "debilidad")`; call `clear_dynamic_memory()`; verify `"criptonita"` and `"debilidad"` are removed from `vault` and `axioms_index`, `scalar_store == {}`, `W_fast_64.norm() == 0`, and `"agua"` remains in `vault`.
- `test_load_brain_backwards_compatible`: `load_brain({"dim": 16, "vault": {...}, "rotors": {}, "axioms_index": {}})` initializes `W_fast_64` and `P_inv_64` to `(16, 16)` `float64` cleanly.

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_model_sm.py -v`
Expected: FAIL (`AttributeError` for missing new methods).

- [ ] **Step 3: Update `cgrm_model.py`**

- Delete duplicate `_invalidate_cache`, `resolve_word`, `vec` at lines 788–802.
- Initialize `W_fast_64`, `P_inv_64` (`(1.0 / 1e-4) * torch.eye(dim, dtype=torch.float64)`), `scalar_store`, `dynamic_triples`, `_session_vault_keys` in `__init__` and resize/restore them in `load_brain` and `save_brain`.
- Update `force_vec`: resolve via `resolve_word` first; if new, create deterministic unit vector, record in `_session_vault_keys`, invalidate cache.
- Implement `_relation_key_64(s_vec: torch.Tensor, r: str) -> torch.Tensor` in `float64` (uses `R_r @ s_vec` if `r in self.rotors`, else deterministic `rel:{r}` Hadamard binding + `_causal_key`, normalized).
- Implement `assert_relation_64`:
  - Check bivector contradiction on `W_fast_64 @ phi` ONLY if `r not in MULTI_VALUED_RELATIONS`.
  - Apply Sherman-Morrison rank-1 RLS update with `phi_w = math.sqrt(w) * phi`, `k = (P @ phi_w) / (1.0 + phi_w @ P @ phi_w)`, `W += math.sqrt(w) * outer(y - W @ phi, k)`, `P -= outer(k, phi_w @ P)`.
  - Append `(r, o_canon)` to `axioms_index[s_canon]` and `(s_canon, r, o_canon, w)` to `dynamic_triples`.
- Implement `recall_64`, `assert_scalar`, `clear_dynamic_memory`, `known_relations`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_model_sm.py -v`
Expected: All tests in `tests/test_cgrm_model_sm.py` PASS.

---

### Task 3: Transport-Agnostic Execution Engine (`cgrm_engine.py`)

**Files:**
- Create: `c:\Users\Jxue\Documents\CGRM\cgrm_engine.py`
- Test: `c:\Users\Jxue\Documents\CGRM\tests\test_cgrm_engine.py`

**Interfaces:**
- Consumes: `cgrm_schema` (`validate_command`, `CGRMCommand`, `CGRMError`, `ASTExpr` nodes), `cgrm_model.CGRMCompleteModel`.
- Produces:
  - `Multivector` dataclass (`scalar: float`, `bivector: torch.Tensor`, `reversed: bool = False`)
  - `CGRMEngine(model: CGRMCompleteModel)`
    - `.execute_json(raw_json: str) -> dict`
    - `.execute(cmd: CGRMCommand) -> dict`

- [ ] **Step 1: Write failing tests in `tests/test_cgrm_engine.py`**

Cover:
- `test_assert_and_query_single_and_double_wildcard`: assert `(fuego, Causes, vapor)` and scalar `(velocidad, value, 9.81)`; query `o="?"`, `r="?"`, `s="?"`, and `r="?", o="?"`; verify ranked results and sources (`axiom`, `scalar`, `sherman_morrison`, `rotor`).
- `test_eval_scalar_arithmetic_and_logic_float64`: evaluate `(450 * 12) + 89 == 5489.0`, `eq`, `lt`, `gt`, `and`, `or`, `not`, `abs`, `neg`, `inv`, `pow`.
- `test_eval_variable_precedence_scalar_vs_vault`: `"velocidad"` exists in `vault` AND asserted as scalar `9.81`; `mul(velocidad, 2)` returns `19.62`; `dot(velocidad, velocidad)` returns `1.0` (from `vault` unit vector).
- `test_eval_clifford_dot_wedge_geo_rev_and_top_level_vector`:
  - `dot(u, v)`, `wedge(u, v)` match exact `float64` formulas;
  - `geo(u, v)` returns `kind="multivector"` with `reversed=False`; `rev(geo(u, v))` returns `reversed=True` with negated internal bivector;
  - top-level `add(u, v)` returns `kind="vector"` with `norm` and `top_k` (length <= 3), never raw 128 floats.
- `test_eval_domain_errors`: `div(1, 0)`, `inv(0)`, `pow(-1, 0.5)`, `add(geo(u, v), 1)`, and `dot(scalar_only_var, u)` all return `{"ok": False, "code": "ERR_DOMAIN", "error": ...}`.
- `test_state_stats_list_entities_and_clear`: verify `stats` counts, `list_entities` caps vault sample (e.g. <= 50) while listing all scalars & dynamic entities, and `clear` resets session state.

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_engine.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'cgrm_engine'`).

- [ ] **Step 3: Implement `cgrm_engine.py`**

- Implement `CGRMEngine` with `execute_json` (calls `validate_command` with `model.vault.keys()`, `model.known_relations()`, `model.scalar_store.keys()`, `model.resolve_word`) and `execute`.
- Implement `_exec_assert`, `_exec_query` (1- and 2-wildcard support combining axioms, scalars, `recall_64`, and `rotors`), `_exec_eval` (operator-aware `VarNode` lookup, `Cl(2,0)` rotor `add`/`sub`, `Multivector` for `geo`/`rev`, top-level serialization), and `_exec_state`.
- Catch domain/arithmetic errors (`ZeroDivisionError`, `ValueError`, non-finite `math.isnan`/`math.isinf`) and convert to `CGRMError(code="ERR_DOMAIN", ...)` so no traceback ever escapes.

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_engine.py -v`
Expected: All tests in `tests/test_cgrm_engine.py` PASS.

---

### Task 4: MCP Server (`cgrm_mcp_server.py`)

**Files:**
- Create: `c:\Users\Jxue\Documents\CGRM\cgrm_mcp_server.py`
- Test: `c:\Users\Jxue\Documents\CGRM\tests\test_cgrm_mcp.py`

**Interfaces:**
- Consumes: `cgrm_model.CGRMCompleteModel`, `cgrm_engine.CGRMEngine`, `mcp.server.fastmcp.FastMCP`.
- Produces:
  - `create_server(weights_path: str | None = None) -> tuple[FastMCP, CGRMEngine]`
  - MCP tools: `cgrm_assert`, `cgrm_query`, `cgrm_eval`, `cgrm_state`
  - CLI entrypoint: `python cgrm_mcp_server.py` (runs `stdio` transport)

- [ ] **Step 1: Write failing tests in `tests/test_cgrm_mcp.py`**

Cover:
- `test_mcp_server_registers_four_tools`: `create_server(weights_path=None)` creates a `FastMCP` instance with tools `cgrm_assert`, `cgrm_query`, `cgrm_eval`, `cgrm_state`.
- `test_mcp_tools_end_to_end_roundtrip`: call the registered tool functions for `assert` (scalar & relation), `query`, `eval`, and `state(stats/clear)` and verify JSON outputs.
- `test_mcp_tools_return_llm_error_string_on_invalid_input`: calling `cgrm_query` with unknown entity or `cgrm_eval` with division by zero returns a clean single-line `ERR_*` string (no traceback).
- `test_mcp_server_no_stdout_pollution_on_init`: capture `stdout` during `create_server(weights_path=None)` and assert `captured.out == ""`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_mcp.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'cgrm_mcp_server'`).

- [ ] **Step 3: Implement `cgrm_mcp_server.py`**

- Configure `logging` to `sys.stderr` only.
- `create_server(weights_path: str | None = None)`: loads `CGRMCompleteModel(dim=128)` (loading `weights_path` if provided and exists), wraps in `CGRMEngine`, registers 4 tools on `FastMCP("cgrm")`:
  - `cgrm_assert(s: str, r: str, o: str | float, w: float = 1.0) -> str`
  - `cgrm_query(s: str, r: str, o: str, top_k: int = 3) -> str`
  - `cgrm_eval(expr: dict) -> str`
  - `cgrm_state(action: Literal["list_entities", "clear", "stats"]) -> str`
- Each tool delegates to `engine.execute_json(json.dumps(payload, ensure_ascii=False))`. If `result["ok"]` is `False`, returns `result["error"]`; otherwise returns `json.dumps(result, ensure_ascii=False)`.
- `if __name__ == "__main__":` reads `CGRM_WEIGHTS_PATH` (defaulting to `cgrm_brain_weights.pt` next to the script) and calls `mcp.run(transport="stdio")`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/test_cgrm_mcp.py -v`
Expected: All tests in `tests/test_cgrm_mcp.py` PASS.

---

### Task 5: End-to-End Integration & Regression Verification

**Files:**
- Test: `c:\Users\Jxue\Documents\CGRM\tests\test_integration_weights.py`

**Interfaces:**
- Consumes: `cgrm_brain_weights.pt`, `cgrm_mcp_server.create_server`, `app_inference.py`, `cgrm_hybrid.py`.
- Produces: verified green full test suite.

- [ ] **Step 1: Write integration test in `tests/test_integration_weights.py`**

Cover:
- Load real `cgrm_brain_weights.pt` (skip cleanly if absent) via `create_server`.
- Verify `stats` reports `vault_size > 1000` and `rotors_count == 10`.
- Verify accent-insensitive query for `"agua"` / `"oxigeno"` returns results without error.
- Verify `assert` + `eval` (`mul` on scalar `"velocidad"`, `dot` on `"agua"` & `"fuego"`) + `state(clear)` works end-to-end without modifying `cgrm_brain_weights.pt` on disk.
- Verify `import app_inference` and `import cgrm_hybrid` succeed without error.

- [ ] **Step 2: Run full test suite**

Run: `C:\Users\Jxue\Documents\my_venv\Scripts\python.exe -m pytest tests/ -v`
Expected: All unit + integration tests PASS with 0 failures and 0 errors.
