# Changelog

All notable changes to **CGRM** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.0] - 2026-12-31

### Fixed
The first eighteen returned `ok: true` with a wrong value, or with no warning, in at least one of the two engines.

- **The margin of a formula that bends within the `err` is no longer too small, or zero.** `x**2` with `x = 0 ± 0.5` said ±0 and now says ±0.35. The engines recalculate such a formula at up to 16381 fixed points and report the standard deviation, the mean and the interval that holds 95% of the results. Exact cases and sums give the same numbers as before. Statistics, fits, `solve` and `integrate` follow the same rule. See [How far to trust `err`](README.md#how-far-to-trust-err).
- **`integrate` sees a narrow peak at the ends of a long interval, or at 0.** `integrate(exp(-x**2), x, 0, 1e6)` was `0`. If every point it calculates is zero, a note warns that a peak may be hidden between them.
- **`bind` works with `code`.** It was ignored without a word, and later formulas used the old value of the name.
- **`1/s` is not labelled `Hz`.** `sqrt(k/m)` said `10 Hz`, but it is an angular frequency: 10 rad/s, or 1.59 Hz. `Hz` is still accepted in `unit`.
- **15 atomic weights follow the current table of the [CIAAW](https://www.ciaaw.org/atomic-weights.htm):** F, Al, Ar, Sc, Mn, Y, Zr, Rh, Gd, Tb, Ho, Tm, Lu, Hf and Au. The largest change is in Ar, 0.005%. A note says when an element has no standard weight, such as Tc.
- **A value that does not fit in float64 is an error,** as a number (`1e400`), after its unit is converted, and in `inv(1e-310)`. It was stored as infinity or `null`.
- **Very large or very small numbers keep their margin.** The `err` of a result near `1e-300` was 0, and the `stdev` of values near `1e-200` was 0. The margin is now right, and statistics refuse values whose squares do not fit in float64.
- **The exponent of a unit goes up to 99.** Beyond 2 billion, Rust gave a wrong unit.
- **`3^2` carries a warning.** `^` is exclusive or, as in SHA-256, so the result is 1. The power is `3**2`.
- **`molar_mass("()")` is an error** instead of 0.
- **Variable names are case-sensitive.** `M` and `m` no longer overwrite each other. A name with the wrong case is an error that suggests the declared one. Concept names in the vault stay case-insensitive.
- **`i` is the loop counter only when `repeat > 1`.** Otherwise it is an ordinary variable.
- **Bound results stay correlated.** `a = L; a - L` now has zero uncertainty. `partials` and `error_budget` name the measured variables; a measurement that was replaced later appears as `name@N`.
- **`solve` converges relative to the scale of the problem** instead of accepting any residual below `1e-13`.
- **`==` has no absolute tolerance,** so two different small values are no longer equal. The relative tolerance is still `1e-9`.
- **`integrate` keeps the unit and uncertainty** of the integrand and the bounds, and `solve` keeps the uncertainty of the equation.
- **`integrate` refines until it converges,** and returns `ERR_DOMAIN` when it does not, as with `1/x**2` from -1 to 1.
- **`+` and `-` use IEEE-754 arithmetic.** `1 + 2` is `3`. Their `trace` path is now `scalar_f64` instead of `rotor_cl20` or `ieee754_f64_fallback`.
- **Constants match the 2022 CODATA adjustment.** `m_e`, `m_p`, `eps_0`, `mu_0` and the units `Da` and `amu` still had the 2018 values.
- **Built-in constants are read-only,** as documented. `c_0 = 1` is now an error instead of changing later results.
- **Very nested or long expressions return `ERR_SYNTAX`** instead of ending the process. The limits are 64 nested levels and 256 chained operations per statement.
- **A very long unit no longer ends the Rust process.** The limit is 64 characters, as in Python.
- **Names with any letter (`λ`) or a first `_`** work in Python, as they did in Rust. A name over 64 characters is `ERR_SYNTAX` in both.
- **Units are read as people write them:** `J/(kg K)`, `N·m`, `m/s²`, `kΩ`. A product after a division, as in `J/kg K`, can mean two things, so it is an error that asks for parentheses.
- **`d^2` with a unit or a decimal is an error that says how to write a power.**
- **The MCP server of the Windows program accepts `null`** for an argument that is left out.
- **`w: true` is `ERR_SYNTAX` in Python,** as it already was in Rust.
- **`unit` on a relational triple is an error in Python,** as it already was in Rust.

### Added
- **Functions:** `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `gamma`, `erf`, `erfc`, `min` and `max`, with units and uncertainty, in both engines. Angles are in radians.
- **Lists of data:** `o` in `assert` takes up to 512 numbers that share a unit, and `err` takes one value or one per number. Arithmetic goes value by value, and `x[0]` is the first value.
- **Statistics:** `len`, `sum`, `mean`, `median`, `stdev`, `variance`, `pstdev`, `pvariance` and `sem`.
- **Fits:** `fit_line`, `fit_poly` (degree 1 to 5) and `fit_curve` (up to 10 parameters), with the unit and standard error of each parameter. `f = fit_line(x, y)` creates `f_slope` and `f_intercept`, which stay correlated in later calculations. Each point weighs by its own `err`, also after a formula, as in `fit_line(t, log(N))`. An `err` that all the points share, as in `N/c`, reaches the results and does not change the weights.
- **Tests:** `t_test`, `t_test_pooled`, `t_test_paired`, `chi2_test` and `anova`, with a two-sided or upper-tail `p`.
- **`nonlinear` in the result of `eval`,** with `mean` and `interval_95`, when the formula bends within the `err`. `err_max` is `null` when the formula has no limit in that range.
- **A note when a comparison is too close,** as in `a < b` with values that differ by less than twice their `err`.
- **`notes` in the result of `eval`** says what a statistical result assumes.
- **`unit` in the MCP tool `cgrm_assert`,** in both servers.
- **Counting words as units:** `count`, `particles`, `atoms`, `nuclei`, `molecules`, `ions`, `electrons`, `photons`, `events` and `decays`, in singular or plural, are plain numbers. `1200 counts / 60 s` is `20 1/s`. Times also accept `d`, `days`, `hours` and `minutes`.
- **Instructions for the model:** the MCP tools explain case-sensitive names and temperature differences.
- **Temperature differences:** the units `delta_degC` and `delta_K` have no 273.15 offset and accept negative values.
- **The grammar `cgrm.gbnf` covers `code`, `repeat`, `unit`,** lists, `tan` and `log10`, which the engines already accepted or accept now.
- **`numpy` is a declared dependency** of the Python package, which already used it.

### Changed
- **The license is Apache 2.0,** with Xue Studios LLC in the [notice](NOTICE). It was MIT. Versions 1.2.0 and older stay under MIT.
- **The repository is now [Xue-Studios/CGRM](https://github.com/Xue-Studios/CGRM).** GitHub redirects the old address.
- **Rust API:** `err` in `CgrmCommand::Assert` is now `Option<Uncertainty>`, which holds one value or one per number. The JSON contract still accepts a plain number.
- **New logo and website.** The logo is a gnomon: two vectors from one point, and the area they form. The website and the README explain each check in plain words.
- **The website shows the 20 benchmark runs one by one** instead of totals. Some of the lone answers were cut off or may have been misread.
- **The live comparison gives the same 700 tokens to both sides.** The model alone had 260.
- **The live comparison calculates with `cgrm-rs`,** compiled to WebAssembly, instead of its own JavaScript engine. It now knows units, constants, `solve`, `integrate`, lists of data, fits and tests, and gives the same results and errors as the program. A refused calculation is shown as the answer.
- **The live comparison corrects the model once.** When commands could not run because of how they were written, the model gets the reason and a second try, and the page says so. A question that CGRM refuses, such as `5 m + 3 s`, gets none.
- **`CgrmEngine::limit_steps`** bounds the work of a public server and returns `ERR_LIMIT`. The program and its MCP server have no such limit.
- **`benchmarks/compare.py` is a new test:** 48 questions, the same tokens with and without CGRM, a reader that accepts fractions, and every reply saved.
- **The Windows program needs nothing installed.** Version 1.2.0 did not start on a PC without the Visual C++ runtime.
- **GitHub Actions builds the release files** and tries the Windows program before packing it. The same source and compiler give the same `cgrm.exe`, so anyone can check where it comes from.
- **The properties of `cgrm.exe` say who made it** and its version.
- **`cgrm-rs` is also a Rust library,** `cgrm`, besides the program. `cgrm::blocks` is for apps that put CGRM behind a model: it says whether a question needs it and runs the `<cgrm>` blocks. It recognises questions with units such as `47 uF` or `20 metros`.
- **The Windows program is only for agents,** which start it by themselves with `mcp` or `exec`. It opens no network connections. A double click says so and waits for Enter. [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) is the program for people.

### Removed
- **`cgrm ui`, the workbench inside the program, and `cgrm proxy`,** which connected local models such as Ollama. CGRM-Lab does both.
- **`cgrm init`.** The [README](README.md#in-your-agent) has the settings to paste in your agent.
- **`cgrm bench`.**
- **`cgrm-hybrid`, the chat in a terminal of the Python package,** and its module `cgrm.hybrid`. CGRM-Lab is the chat. The part that the benchmarks need is now `benchmarks/turn.py`.

## [1.2.0] - 2026-12-28

### Added
- **SI Dimensional Analysis Kernel (`src/cgrm/science.py`, `cgrm-rs/src/science.rs`):** Exact 7-base SI dimension tracking (`[m, kg, s, A, K, mol, cd]`) with automatic SI prefix & unit conversion (`cm`, `km`, `nm`, `degC -> K`, `eV -> J`, `atm`, `L`, `deg -> rad`, `m/s^2`, `J/(mol*K)`, etc.), strict `ERR_DIMENSION_MISMATCH` enforcement, and `ERR_PHYSICAL_BOUND` guardrail (`T < 0 K`).
- **CODATA 2022 Constants & 118-Element IUPAC Periodic Table:** Built-in read-only physical constants (`c_0`, `h_planck`, `hbar`, `k_B`, `N_A`, `R_gas`, `e_charge`, `G_grav`, `g_0`, `m_e`, `m_p`, `eps_0`, `mu_0`, `sigma_sb`, `F_faraday`, `pi`, `euler_e`) with official uncertainties, plus `molar_mass(Formula)` returning exact SI `kg/mol` (zero ConceptNet required).
- **Dual Numerical Solvers & Scientific Functions:** Added `solve(expr, var, x0)` (Newton-Raphson using exact `Cl(0,0,1)` dual derivatives), `integrate(expr, var, a, b)` (composite 16-point Gauss-Legendre quadrature), and `tan`/`log10` across Python and Rust.
- **Transparent Backpack Proxy (`cgrm proxy`) & Embedded Scientific Workbench (`cgrm ui`):** Lightweight OpenAI-compatible HTTP sidecar with passive fast-path (0 extra tokens on normal chat), active `<cgrm>...</cgrm>` in-memory verification loop, loopback-only CORS + strict route allowlist, and an embedded 3-column Atomic/OpenChamber-style local Workbench UI served directly from `cgrm.exe` (0 Electron/Node.js).
- **Tests:** Added `tests/test_science_kernel.py`, `tests/test_proxy_backpack.py`, and Rust unit tests (`77/77` Python + `9/9` Rust passing).

## [1.1.0] - 2026-12-25

### Added
- **Full Rust (`cgrm-rs`) v1.1.0 Parity & `cgrm init`:** Ported `Cl(0,0,1)` dual numbers, `u32` bitwise ops, compact DSL + bounded `repeat: 1..1024`, `eval(bind)`, and `trace` into the standalone ~1 MB native binary, plus `cgrm init [client]` MCP config generator.
- **Clifford Dual Numbers $Cl(0,0,1)$ & Error Theory (`src/cgrm/dual.py`):** First-order multi-variable forward-mode automatic differentiation and exact `float64` uncertainty propagation (`err` field on numeric `assert`), returning exact analytical `partials`, quadrature `err_rss`, worst-case linear `err_max`, `rel_err`, and per-variable `error_budget`.
- **Elementary Transcendental Unary Operators:** Added `sqrt`, `sin`, `cos`, `exp`, and `log` to the canonical AST schema (`src/cgrm/schema.py`, `src/cgrm/cgrm.gbnf`, `src/cgrm/engine.py`, `src/cgrm/mcp_server.py`) for both exact `float64` scalars and dual numbers.
- **Optional Step-by-Step AST Trace (`trace: true` on `eval`):** Emits an ordered post-order execution trace recording each sub-expression, intermediate value/uncertainty, and selected numerical path (`rotor_cl20`, `ieee754_f64_fallback`, `dual_cl001`, `bitwise_u32`, or `clifford_cl128`).
- **32-Bit Unsigned Bitwise Operators & `eval(bind)`:** Added `bit_not`, `bit_xor`, `bit_and`, `bit_or`, `rotr32`, and `add_mod32` (with automatic 8-digit `"hex"` output) plus optional `bind` to store intermediate scalar/dual results for flat multi-step ASTs.
- **Safe Compact DSL & Bounded `repeat` (`src/cgrm/dsl.py`):** Zero-`eval()` recursive-descent compiler supporting infix math/bitwise syntax, hex literals (`0x...`), variadic `add_mod32`, indexed lookups (`k[i]`), and deterministic bounded loops (`repeat: 1..1024`) — achieving $O(1)$ LLM token cost for full 64-round FIPS 180-4 SHA-256 execution (`~11.1 ms` in CGRM).
- **Tests & Benchmarks:** Added `tests/test_dual_error_theory.py`, `tests/test_bitwise_u32_sha.py`, `tests/test_compact_dsl.py`, `benchmarks/benchmark_error_theory.py`, `benchmarks/benchmark_opencode_hard.py`, `benchmarks/benchmark_opencode_sha_cgrm.py`, and `benchmarks/benchmark_opencode_dsl_sha.py` (70/70 tests passing).

## [1.0.0] - 2026-12-21

### Added
- **Canonical 4-Primitive Contract (`cgrm_schema.py`, `cgrm.gbnf`):** Pydantic v2 discriminated union (`assert`, `query`, `eval`, `state`), strict `extra="forbid"` validation, Unicode Spanish identifier support, self-correcting `difflib` and AST operator hints, and 1:1 GBNF grammar mirror for constrained decoding.
- **`float64` Sherman-Morrison RLS & Epistemic Guardrails (`cgrm_model.py`, `cgrm_engine.py`):** Exact `float64` associative memory (`W_fast_64`, `P_inv_64`), Layer-0 crystallized ConceptNet antonym conflict blocking, bivector tension checking (`tau > 0.55`), IEEE-754 `float64` cancellation fallback, and Boros-style byte-exact `SHA-256` replay verification (`state(verify)`).
- **MCP `stdio` Server (`cgrm_mcp_server.py`):** Official MCP tools (`cgrm_assert`, `cgrm_query`, `cgrm_eval`, `cgrm_state`) with `weights_only=True` loading and `stderr`-only logging.
- **Native Rust Core (`cgrm-rs/`):** Zero-Python standalone `f64` binary (`cgrm`, ~1.0 MB) with `mcp`, `exec`, and `bench` subcommands, pickle-free binary checkpoint exporter (`export_to_rust.py`), and 37× faster vault loading.
- **Public Landing & Live In-Browser Verifier Lab (`docs/`):** Deployed to [https://cgrm.xuestudios.com/](https://cgrm.xuestudios.com/) with interactive `Float64Array` Verifier Lab, multi-model benchmark charts, and 20-run audit matrix.
- **Distributable Packaging & CI:** PEP 621 `pyproject.toml` (wheel + sdist + CLI entrypoints `cgrm-mcp`, `cgrm-hybrid`, `cgrm-export`), crates.io-ready `cgrm-rs/Cargo.toml`, GitHub Actions CI (`pytest` + `cargo test`), and governance files (`LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`).
