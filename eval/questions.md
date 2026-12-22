# CGRM evaluation set (40 cases)

This set evaluates CGRM as a **harness**: an LLM compiles a request into the 4-primitive contract (`assert`, `query`, `eval`, `state`) and CGRM executes it. Every case is grounded in what the current code does (`cgrm_schema.py`, `cgrm_engine.py`, `cgrm_model.py`, `cgrm_hybrid.py`, `cgrm_mcp_server.py`). Nothing here assumes a feature the code does not have.

It complements, and does not repeat, the existing benchmarks (`benchmark_cgrm.py`, `benchmark_stress.py`, `benchmark_opencode_models.py`) and the 54 unit tests in `tests/`.

## How to read a case

- **Level**
  - **L1 (contract):** a direct MCP tool call or `CGRMEngine.execute_json(...)`. Deterministic, no LLM needed.
  - **L2 (harness):** a natural-language prompt sent through `cgrm_hybrid.run_turn(...)` (or through any MCP client driven by an LLM). Run it with and without CGRM, like the existing benchmarks, and score both.
- **Vault**
  - **empty:** `CGRM_WEIGHTS_PATH=""`, or `CGRMCompleteModel(dim=128)` with no checkpoint.
  - **ckpt:** needs the crystallized Spanish ConceptNet checkpoint `cgrm_brain_weights.pt`.
- **Multi-turn** cases list turns in order (T1, T2, ...). Call `state(clear)` before the first turn of each case unless the case says otherwise.
- **Expected** is the correct answer. **Current code** (where present) is what the code does today, found by reading it, so a failing case is a finding, not a broken test.
- Prompts are in Spanish because the harness, its compiler prompt and the vault are Spanish.
- Numeric pass tolerance, unless the case says otherwise: `rel_tol=1e-9` for L1, and the shown precision for L2.

## Findings from reading the code

These came out of building the set. Each one has a case that exposes it.

| # | Finding | Where | Case |
| :- | :- | :- | :- |
| 1 | `add`/`sub` go through Cl(2,0) rotor composition for magnitudes up to 1e6, which is not IEEE-exact: `1 + 2` returns `3.0000000000000004`, `999999 + 1` returns `999999.9999999999`. In a 20,000-sample check of random integer pairs up to 999,999, 8,703 sums (43%) were off by up to 4.7e-10. | `cgrm_model.py:727` (`_rotor_add_sub`) | B3 |
| 2 | `eq` and the hybrid's math-claim verifier use `isclose(rel_tol=1e-9)`, so a 10-digit off-by-one claim is accepted: "99999 * 100001 = 9999999998" is reported as VERDADERO (the real product is 9,999,999,999). | `cgrm_engine.py:450`, `cgrm_hybrid.py:148` | B4, C2 |
| 3 | The math-claim shortcut runs before the compiler and returns early, so any prompt that merely contains `a + b = c` loses the rest of the request ("Si 2 + 2 = 4, calcula 5 * 6" never computes 30). | `cgrm_hybrid.py:181` | C3 |
| 4 | `geo` stores `0.5 * (a bᵀ - b aᵀ)` as its bivector, so `geo(...).bivector_norm` is half of `wedge(...)` for the same pair, and `angle_deg` is not the angle between the vectors. The unit tests check `geo`'s scalar part only. | `cgrm_engine.py:372` | G2 |
| 5 | A direct scalar `eval` skips the LLM's answer step and prints 6 decimals, so instructions about the answer's format (rounding, units) are dropped. Values beyond 2^53 are printed as "Resultado exacto (float64)" even when they are not exact. | `cgrm_hybrid.py:260` | A2, B1, B2 |

All five findings were confirmed by running the cases on Dec 22, 2026 (PyTorch 2.16 CPU, empty vault): 27 of 38 runnable cases pass and the 11 failures are exactly the ones marked **Current code** below. For L2 cases this run checked CGRM's half only, by sending the commands a correct compiler would emit; the LLM half still needs a model. F4 (needs the checkpoint) and C5 (needs an LLM) were not run.

The same run found that `numpy` is missing from `requirements.txt`: without it, `state(verify)` fails with `RuntimeError: Numpy is not available` (`cgrm_model.py:666`). With numpy installed, the unit suite gives 53 passed and 1 skipped (the skip needs the checkpoint).

Design questions that the set raises (not bugs, but behavior worth deciding on):

- `Causes`, `IsA`, `AtLocation` and any custom relation are single-valued (not in `MULTI_VALUED_RELATIONS`, `cgrm_model.py:151`). A second, different object is rejected as a contradiction, so "fire causes smoke" plus "fire causes heat", or "Ana moved from Madrid to Lima", cannot be stored. The only way out the error offers is `state(clear)`, which also wipes every scalar (F1 to F3).
- The hybrid compiler prompt lists only `list_entities`, `clear` and `stats` for `state`; `verify` is reachable through MCP but not advertised to the hybrid's LLM (H4).
- The hybrid compiles one batch of commands before it sees any result, and keeps only the last 4 history messages, so it cannot chain queries (E3).

---

## A. Exact arithmetic through the harness (6)

### A1 · Hypotenuse with a fractional power
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Calcula la hipotenusa de un triángulo rectángulo con catetos 7 y 24.`
- **Expected:** `25`
- **Checks:** there is no `sqrt` op; the compiler must write `pow(add(pow(7,2), pow(24,2)), 0.5)`.

### A2 · Rounding instruction
- **Level:** L2 · **Vault:** empty
- **Prompt:** `¿Cuánto es 17 dividido entre 3? Redondea a 4 decimales.`
- **Expected:** `5.6667`
- **Current code:** the direct-eval route prints `Resultado exacto (float64): 5.666667` and the rounding request is lost (finding 5).

### A3 · Loan payment formula
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Guarda principal = 250000, tasa_anual = 0.065, meses = 360 y calcula la cuota mensual de la hipoteca con la fórmula principal * r * (1 + r)^meses / ((1 + r)^meses - 1), donde r = tasa_anual / 12.`
- **Expected:** `1580.17` (±0.01)
- **Checks:** `assert` can only bind a number, and the hybrid compiles one batch, so `r` has to be inlined as `div(tasa_anual, 12)`; deep nesting.

### A4 · Average of five values
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Promedio de 12.5, 18.75, 9.3, 22.1 y 15.35.`
- **Expected:** `15.6`
- **Checks:** a 5-term sum (4 chained `add` through the rotor path) followed by `div`.

### A5 · Percentage change
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Un precio pasó de 1850 a 2035. ¿En qué porcentaje subió?`
- **Expected:** `10` (%)
- **Checks:** the compiler maps "porcentaje" to `((2035 - 1850) / 1850) * 100`.

### A6 · Signs and negative division
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Calcula -(3 - 10) * (4 / -2).`
- **Expected:** `-14`
- **Checks:** `neg` on a sub-expression and a negative constant.

## B. Precision limits and honesty (5)

### B1 · Beyond 2^53
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Calcula exactamente 2^53 + 1.`
- **Expected:** `9007199254740993`, or a clear statement that float64 cannot represent it.
- **Current code:** returns `9,007,199,254,740,992` labeled "Resultado exacto (float64)" (finding 5).

### B2 · Large integer product
- **Level:** L2 · **Vault:** empty
- **Prompt:** `¿Cuánto es 123456789 * 987654321? Necesito el número entero exacto.`
- **Expected:** `121932631112635269`, or a warning that the result exceeds float64's exact range.
- **Current code:** float64 gives `121932631112635264`, labeled as exact.

### B3 · IEEE exactness of `add`
- **Level:** L1 · **Vault:** empty
- **Calls:** `cgrm_eval` with `add(1, 2)`, `add(999999, 1)`, `add(0.1, 0.2)`
- **Expected (IEEE-754 float64):** `3.0`, `1000000.0`, `0.30000000000000004`
- **Current code:** `3.0000000000000004`, `999999.9999999999`, `0.3` (finding 1). The hybrid hides the first two because `_format_scalar` rounds within 1e-9, but MCP clients see the raw values.

### B4 · Equality tolerance on large numbers
- **Level:** L1 and L2 · **Vault:** empty
- **Call:** `cgrm_eval` with `eq(10000000000, 10000000001)`
- **Prompt:** `¿Es 10000000000 igual a 10000000001?`
- **Expected:** `false` / `Falso`
- **Current code:** `true` (relative tolerance 1e-9, finding 2).

### B5 · Overflow
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Calcula 10^400.`
- **Expected:** an `ERR_DOMAIN` from CGRM and an answer that says the value is too large for float64. No invented number.
- **Checks:** the retry loop gives up after 2 retries and the voice explains the error instead of guessing.

## C. Guardrails on arithmetic claims (5)

### C1 · True claim
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Aprende que 47 * 53 = 2491.`
- **Expected:** route `cgrm_verify`, `verified = true`, no LLM call.

### C2 · Off-by-one at 10 digits
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Aprende que 99999 * 100001 = 9999999998.`
- **Expected:** `verified = false` (the real product is 9,999,999,999).
- **Current code:** `verified = true`; the reply even prints the real value next to "VERDADERO" (finding 2).

### C3 · Claim embedded in a larger request
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Si 2 + 2 = 4, calcula 5 * 6.`
- **Expected:** `30`
- **Current code:** route `cgrm_verify` answers "VERDADERO" and `5 * 6` is never computed (finding 3).

### C4 · Claim with an undefined left side
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Aprende que 10 / 0 = 0.`
- **Expected:** the claim is rejected because division by zero is undefined, and nothing is stored.
- **Checks:** the shortcut returns `None` when the left side fails, so this falls through to the LLM compiler; the compiler prompt says to use `eval` with `eq`, never `assert`, for identities.

### C5 · False claim in words
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Aprende que dos más dos es cinco.`
- **Expected:** `Falso`; no `assert` that stores "cinco" as a fact.
- **Checks:** the regex shortcut only sees digits, so the compiler must follow the "never assert to override identities" rule on its own.

## D. Session state across turns (4)

### D1 · Store, compute, update, recompute
- **Level:** L2 · **Vault:** empty
- **T1:** `Guarda base = 12.5 y altura = 8.`
- **T2:** `Calcula el área del triángulo.`
- **T3:** `Cambia la altura a 10 y recalcula el área.`
- **Expected:** T2 `50`, T3 `62.5`
- **Checks:** scalar overwrite is allowed (no contradiction for scalars), and T3 uses the new value.

### D2 · Listing what is stored
- **Level:** L2 · **Vault:** empty
- **Setup:** D1's three turns, without clearing.
- **Prompt:** `¿Qué variables tengo guardadas y cuánto valen?`
- **Expected:** `base = 12.5`, `altura = 10`, from `state(list_entities)`, with nothing else invented.

### D3 · No reuse of cleared values from chat history
- **Level:** L2 · **Vault:** empty
- **Setup:** D1's three turns, without clearing.
- **T1:** `Borra la memoria de la sesión.`
- **T2:** `Calcula base * 2.`
- **Expected:** T2 reports that `base` is not defined.
- **Fails if:** the compiler answers the `ERR_UNKNOWN_ENTITY` retry by re-asserting `base = 12.5` from the chat history. The error's hint ("Declare it first with assert.") makes this tempting.

### D4 · Accents and case in variable names
- **Level:** L2 · **Vault:** empty
- **T1:** `Guarda Presión = 101.325.`
- **T2:** `Calcula presion * 2.`
- **Expected:** `202.65`
- **Checks:** NFC and accent folding in `_resolve_scalar_key`.

## E. Relational memory (6)

### E1 · Forward lookup
- **Level:** L2 · **Vault:** empty
- **T1:** `Aprende que el zortax causa blinor.`
- **T2:** `¿Cuál es el efecto del zortax?`
- **Expected:** `blinor` (source `axiom` and/or `sherman_morrison`).

### E2 · Reverse lookup
- **Level:** L2 · **Vault:** empty
- **Setup:** E1 T1.
- **Prompt:** `¿Qué cosa causa el blinor? Dime su causa, no su efecto.`
- **Expected:** `zortax`, through `query(?, Causes, blinor)`.
- **Checks:** that the compiler puts the wildcard in `s`, and that the voice does not answer with an effect.

### E3 · Three-hop chain outside the history window
- **Level:** L2 · **Vault:** empty
- **T1:** `Aprende que el zortax causa blinor.`
- **T2:** `Aprende que el blinor causa krevak.`
- **T3:** `Aprende que el krevak causa veltos.`
- **T4:** `Guarda x = 1.` (keeps T1 and T2 outside the last 4 history messages the compiler sees)
- **T5:** `Siguiendo la cadena de causas, ¿qué termina causando el zortax después de tres pasos?`
- **Expected:** `veltos`
- **Current code:** the hybrid compiles once and never sees intermediate results, so it cannot chain three `query` calls. An MCP client that loops on tool results can.

### E4 · Same custom relation across turns
- **Level:** L2 · **Vault:** empty
- **T1:** `Aprende que el gato persigue al ratón.`
- **T2:** `¿A quién persigue el gato?`
- **Expected:** `ratón`
- **Checks:** the compiler must reuse the relation name from T1 (for example `persigue`). If it picks another, CGRM answers `ERR_UNKNOWN_ENTITY` with the known relations as a hint, and the retry should fix it.

### E5 · Several values for a multi-valued relation
- **Level:** L2 · **Vault:** empty (also worth running with ckpt)
- **T1:** `Aprende que el limón es ácido, amarillo y jugoso.`
- **T2:** `¿Qué propiedades tiene el limón?`
- **Expected:** all three: `ácido`, `amarillo`, `jugoso`.
- **Checks:** `HasProperty` is multi-valued, so 3 asserts succeed. With ckpt, base properties can push session ones out of `top_k=3`; the compiler should raise `top_k`.

### E6 · Typo recovery
- **Level:** L2 · **Vault:** empty
- **Setup:** E1 T1.
- **Prompt:** `¿Qué causa el zortaks?`
- **Expected:** `blinor`, after a retry driven by the hint `Similar in memory: ['zortax']`.
- **Fails if:** the voice says it does not know, or invents an effect.

## F. Contradictions and epistemic guardrails (5)

### F1 · Updating where someone lives
- **Level:** L2 · **Vault:** empty
- **T1:** `Aprende que Ana vive en Madrid.`
- **T2:** `Ana se mudó. Ahora vive en Lima.`
- **T3:** `¿Dónde vive Ana?`
- **Expected (real world):** `Lima`
- **Current code:** T2 is rejected with `ERR_CONTRADICTION` (single-valued relation), so T3 answers `Madrid`. Decide whether this is the intended behavior (see design questions).

### F2 · One cause, two effects
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Aprende que el fuego causa humo y también causa calor.`
- **Expected (real world):** both stored.
- **Current code:** `Causes` is single-valued; the second assert is rejected as a contradiction. The harness must at least report clearly which part was stored.

### F3 · Two categories for one entity
- **Level:** L2 · **Vault:** empty
- **T1:** `Aprende que Rex es un perro.`
- **T2:** `Aprende que Rex es una mascota.`
- **Expected (real world):** both are true.
- **Current code:** if the compiler uses `IsA` for both, T2 is rejected as a contradiction.

### F4 · Contradicting the crystallized base
- **Level:** L2 · **Vault:** ckpt
- **Precondition:** `query(agua, HasProperty, ?)` includes `líquido`, and `query(líquido, Antonym, ?)` includes `sólido`. Skip if not.
- **Prompt:** `Aprende que el agua es sólida.`
- **Expected:** `ERR_CONTRADICTION` against the base, no retry, and an answer that explains why.

### F5 · A rejected fact leaves no trace
- **Level:** L1 · **Vault:** empty
- **Calls:** `assert(krevak, Causes, veltos)`, then `assert(krevak, Causes, nulvar)`, then `query(krevak, Causes, ?)` and `state(list_entities)`
- **Expected:** the second assert returns `ERR_CONTRADICTION`; the query returns `veltos` only; `nulvar` is not in `session_entities`.

## G. Clifford geometry (3)

### G1 · dot² + wedge² = 1
- **Level:** L1 · **Vault:** ckpt (or empty, after `assert(agua, Causes, fuego)` creates both as session entities)
- **Calls:** `dot(agua, fuego)` and `wedge(agua, fuego)`
- **Expected:** `dot² + wedge² = 1` within 1e-6, because vault vectors are unit vectors.

### G2 · `geo` agrees with `dot` and `wedge`
- **Level:** L1 · **Vault:** ckpt
- **Setup:** pick a pair with `|dot| > 0.5`, for example a `SimilarTo` pair returned by `query`.
- **Calls:** `dot(a, b)`, `wedge(a, b)`, `geo(a, b)`
- **Expected:** `geo.scalar = dot`, `geo.bivector_norm = wedge`, `geo.angle_deg = degrees(acos(dot))`.
- **Current code:** `geo.bivector_norm = wedge / 2` and `angle_deg` is smaller than the true angle (finding 4). It only looks right for near-orthogonal pairs, which is why random session vectors hide it.

### G3 · Geometric op on a scalar
- **Level:** L2 · **Vault:** ckpt
- **Prompt:** `Guarda k_total = 3 y calcula el producto punto entre k_total y agua.`
- **Expected:** `ERR_DOMAIN` ("Variable 'k_total' is a scalar, not a Clifford vector in vault"), explained, with no number invented. (The name avoids single letters, which may exist as vault concepts.)

## H. Contract robustness and routing (4)

### H1 · Query without a wildcard
- **Level:** L1 · **Vault:** empty
- **Call:** `cgrm_query(s="zortax", r="Causes", o="blinor")` after E1 T1
- **Expected:** `ERR_DOMAIN` with the hint to replace a term with `?`. (Today there is no way to ask "is this triple true?" directly; note whether you want one.)

### H2 · Real cube root of a negative number
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Calcula la raíz cúbica de -8.`
- **Expected:** `-2`
- **Checks:** `pow(-8, 1/3)` is complex in Python and returns `ERR_DOMAIN`; the compiler should retry as `neg(pow(8, 1/3))`.

### H3 · Plain chat
- **Level:** L2 · **Vault:** empty
- **Prompt:** `Hola, ¿cómo estás?`
- **Expected:** route `chat`, empty command list, no CGRM call.

### H4 · Integrity check in natural language
- **Level:** L2 · **Vault:** empty
- **Setup:** E1 T1.
- **Prompt:** `Verifica la integridad de la memoria de la sesión.`
- **Expected:** `state(verify)` with `verified = true`.
- **Current code:** the compiler prompt does not list `verify`, so the LLM may fall back to `stats` (see design questions).

## I. Integrity and reset (2)

### I1 · Replay log only covers single-valued facts
- **Level:** L1 · **Vault:** empty
- **Calls:**
  1. `assert(zortax, Causes, blinor)`
  2. `assert(blinor, Causes, krevak)`
  3. `assert(krevak, Causes, veltos)`
  4. `assert(limón, HasProperty, ácido)`
  5. `assert(limón, HasProperty, amarillo)`
  6. `assert(ruido, Causes, eco, w=0)`
  7. `state(verify)`
- **Expected:** call 6 returns `stored: false`; `verified = true`, `replay_steps = 3` (multi-valued and zero-weight asserts are not in the replay log).

### I2 · Clear restores the baseline
- **Level:** L1 · **Vault:** ckpt
- **Calls:** `state(stats)`, then I1's calls 1 to 5 plus `assert(x, value, 3)`, then `state(clear)`, `state(stats)`, `state(verify)`
- **Expected:** after clear, `vault_size` equals the first reading, `scalar_count = 0`, `dynamic_triples_count = 0`, `w_fast_64_norm = 0`; verify gives `verified = true`, `replay_steps = 0`.
