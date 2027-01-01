---
name: cgrm-verifier
description: Deterministic float64 scientific verifier for LLMs. Use whenever a task requires exact physics/chemistry calculations, SI dimensional validation, CODATA 2022 constants, IUPAC molar mass, Cl(0,0,1) error propagation, Newton-Raphson root solving, numerical integration, statistics, line and curve fits, t, chi-square and ANOVA tests, or 32-bit bitwise/SHA-256 math without hallucination or Chain-of-Thought drift.
---

# CGRM Scientific Verifier Skill

Use the standalone `cgrm` binary (`cgrm exec '<json>'`) as a zero-server, sub-millisecond deterministic coprocessor whenever exact scientific or mathematical verification is needed.

## 1. Install or Locate `cgrm`

Check if `cgrm` is already available:
```bash
cgrm exec '{"op":"eval","code":"2+2"}'
```

If not installed:
- **Windows (prebuilt binary):** download `cgrm-v1.2.0-windows-x86_64.zip` from https://github.com/JXUE0/CGRM/releases/latest and put `cgrm.exe` on `PATH` (or run `./cgrm.exe`).
- **Build from source (Rust):** `git clone https://github.com/JXUE0/CGRM && cd CGRM/cgrm-rs && cargo build --release`
- **Python fallback:** `pip install git+https://github.com/JXUE0/CGRM.git`

## 2. One-Shot Verification Pattern (No Server or MCP Needed)

Pass a JSON array of commands to `cgrm exec` to run a full multi-step scientific calculation in one call:

```bash
cgrm exec '[{"op":"assert","s":"L","r":"len","o":145,"err":0.4,"unit":"cm"},{"op":"eval","code":"2*pi*sqrt(L/g_0)"}]'
```

### Supported Scientific Capabilities
- **Variable names are case-sensitive:** `M` and `m` are two variables. Write each name in an expression exactly as you declared it.
- **SI Dimensional Analysis (`[m, kg, s, A, K, mol, cd]`):** pass `"unit"` on `assert` (`cm`, `km`, `nm`, `degC`, `K`, `eV`, `atm`, `L`, `m/s^2`, `J/(mol*K)` or `J/(mol K)`, `g/mol`, etc.). Rejects invalid operations (`m + s`, `exp(m)`, `sqrt(m)`) with `ERR_DIMENSION_MISMATCH` and `T < 0 K` with `ERR_PHYSICAL_BOUND`. The unit `1/s` can be hertz, becquerels or radians per second: name the one that the formula gives.
- **Temperature differences:** `degC` and `K` are absolute temperatures. For a change in temperature (`ΔT` in `m*c*ΔT`), use `delta_degC` or `delta_K`.
- **Comparisons:** `==` is relative to the size of the values. Write `a == b`, not `a - b == 0`.
- **Uncertainty:** pass `"err"` (one standard deviation) on `assert` to get `partials` (exact derivatives), `err_rss`, `err_max`, `rel_err` and `error_budget`. Inputs are taken as independent.
- **A formula that bends within the `err`** (`x**2` at `0 ± 0.5`) also returns `nonlinear`, with the `mean` and the `interval_95` that holds 95% of the results. Report that interval, because `value ± err_rss` is not symmetric there. A `WARNING` note means that the `err_rss` is only a rough width; say so in the answer.
- **CODATA 2022 Constants (read-only, SI):** `pi`, `euler_e`, `c_0`, `h_planck`, `hbar`, `k_B`, `N_A`, `R_gas`, `e_charge`, `G_grav`, `g_0`, `m_e`, `m_p`, `eps_0`, `mu_0`, `sigma_sb`, `F_faraday`.
- **IUPAC Periodic Table (118 elements):** `molar_mass(H2O)` or `molar_mass("Ca(OH)2")` returns SI `kg/mol`, with the standard atomic weights of the CIAAW. For an element without one, such as `Tc` or `Ra`, a note says which isotope it used.
- **Dual Solvers & Functions:** `solve(expr, var, x0)` (Newton-Raphson), `integrate(expr, var, a, b)` (adaptive Gauss-Legendre; divergent integrals return `ERR_DOMAIN`; split the interval at a peak narrower than about 1/250 of it), `sqrt`, `exp`, `log` (natural), `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(y, x)`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `gamma`, `erf`, `erfc`, `abs`, `min`, `max`. Angles are in radians.
- **Lists of data:** `"o"` on `assert` can be a list of up to 512 numbers that share the `"unit"`; `"err"` is one number or one per value. Arithmetic goes value by value (`2*x`, `x*y`), and `x[0]` is the first value. `len`, `sum`, `mean`, `median`, `stdev` and `variance` (sample), `pstdev` and `pvariance` (population), `sem`.
- **Fits:** `f = fit_line(x, y)` creates `f_slope` and `f_intercept`; `f = fit_poly(x, y, 2)` creates `f_c0`, `f_c1`, `f_c2` (degree 1 to 5); `f = fit_curve(y, A*exp(-k*x), A=1, k=k0)` fits any expression from starting values, which carry the unit of the parameter. With `err` on `y` the points weigh `1/err**2` and the errors of the fit come from it; without it they come from the scatter. `x` is taken as exact.
- **Known laws:** `law(pendulum, g, L=L, T=T)` writes the formula of a law, solved for `g`; `law(pendulum, g, f)` takes it from `f = fit_line(L, T**2)`. Prefer it to writing the formula, because units don't show a wrong factor. `law("pendulum period")` without values says which laws are near those words, with their symbols. If the library lacks the law, write the formula and say that it isn't from the library. Report the condition in `notes`.
- **Tests, all two-sided:** `t_test(a, b)` (unequal variances), `t_test_pooled(a, b)` (equal variances), `t_test_paired(a, b)`, `t_test(a, mean)`, `chi2_test(observed, expected)`, `anova(a, b, c)`. Read `p`.
- **`notes` in a result says what it assumes.** Report it with the number.
- **32-Bit Bitwise + Bounded Loops:** `rotr32`, `add_mod32`, `^` (exclusive or; a power is `**`), `&`, `|`, `~`, hex `0x...`, and `"repeat": 1..1024`. With `repeat` above 1, `i` is the loop counter; otherwise it is an ordinary variable.
- **Limits per statement:** 64 nested levels and 256 chained operations. Split a longer expression into assignments separated by `;`.

## 3. Self-Correction Rule

- If `cgrm exec` returns `"ok": false` with `ERR_DIMENSION_MISMATCH`, `ERR_PHYSICAL_BOUND`, `ERR_DOMAIN`, or `ERR_SYNTAX`, read the error and `HINT`, fix the formula or units, and re-run `cgrm exec` before answering the user.
- Always report the exact verified numeric value, SI unit, and RSS uncertainty returned by CGRM.
