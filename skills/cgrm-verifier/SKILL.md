---
name: cgrm-verifier
description: Deterministic float64 scientific verifier for LLMs. Use whenever a task requires exact physics/chemistry calculations, SI dimensional validation, CODATA 2022 constants, IUPAC molar mass, Cl(0,0,1) error propagation, Newton-Raphson root solving, numerical integration, or 32-bit bitwise/SHA-256 math without hallucination or Chain-of-Thought drift.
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
- **SI Dimensional Analysis (`[m, kg, s, A, K, mol, cd]`):** pass `"unit"` on `assert` (`cm`, `km`, `nm`, `degC`, `K`, `eV`, `atm`, `L`, `m/s^2`, `J/(mol*K)`, `g/mol`, etc.). Rejects invalid operations (`m + s`, `exp(m)`, `sqrt(m)`) with `ERR_DIMENSION_MISMATCH` and `T < 0 K` with `ERR_PHYSICAL_BOUND`.
- **Temperature differences:** `degC` and `K` are absolute temperatures. For a change in temperature (`ΔT` in `m*c*ΔT`), use `delta_degC` or `delta_K`.
- **Comparisons:** `==` is relative to the size of the values. Write `a == b`, not `a - b == 0`.
- **Error Theory (`Cl(0,0,1)` Dual AD):** pass `"err"` on `assert` to get exact analytical `partials`, quadrature `err_rss`, `err_max`, `rel_err`, and `error_budget`.
- **CODATA 2022 Constants (read-only, SI):** `pi`, `euler_e`, `c_0`, `h_planck`, `hbar`, `k_B`, `N_A`, `R_gas`, `e_charge`, `G_grav`, `g_0`, `m_e`, `m_p`, `eps_0`, `mu_0`, `sigma_sb`, `F_faraday`.
- **IUPAC Periodic Table (118 elements):** `molar_mass(H2O)` or `molar_mass("Ca(OH)2")` returns SI `kg/mol`.
- **Dual Solvers & Functions:** `solve(expr, var, x0)` (Newton-Raphson), `integrate(expr, var, a, b)` (adaptive Gauss-Legendre; divergent integrals return `ERR_DOMAIN`), `sqrt`, `sin`, `cos`, `tan`, `exp`, `log`, `log10`.
- **32-Bit Bitwise + Bounded Loops:** `rotr32`, `add_mod32`, `^`, `&`, `|`, `~`, hex `0x...`, and `"repeat": 1..1024`. With `repeat` above 1, `i` is the loop counter; otherwise it is an ordinary variable.
- **Limits per statement:** 64 nested levels and 256 chained operations. Split a longer expression into assignments separated by `;`.

## 3. Self-Correction Rule

- If `cgrm exec` returns `"ok": false` with `ERR_DIMENSION_MISMATCH`, `ERR_PHYSICAL_BOUND`, `ERR_DOMAIN`, or `ERR_SYNTAX`, read the error and `HINT`, fix the formula or units, and re-run `cgrm exec` before answering the user.
- Always report the exact verified numeric value, SI unit, and RSS uncertainty returned by CGRM.
