<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cgrm-logo-dark.svg" />
    <img src="docs/assets/cgrm-logo.svg" alt="CGRM" width="72" height="72" />
  </picture>
</p>

# CGRM: the math backpack for your AI model

Your model reads the question. CGRM does the calculation, checks the units, and returns the number, or the reason there isn't one.

<a href="https://cgrm.xuestudios.com/"><img src="docs/assets/plates/units.png" alt="6,511 small squares in rows of 89. A magnifier shows the last one, in yellow" width="360" /></a>

*Someone said 73 × 89 + 14 is 6,510, and the model agreed. CGRM counted one more.*

**[Website](https://cgrm.xuestudios.com/)** | **[Try it in the browser](https://cgrm.xuestudios.com/cgrm/#try)** | **[CGRM-Lab, the app](https://github.com/Xue-Studios/CGRM-Lab)** | **[v1.3.0 for agents on Windows](https://github.com/Xue-Studios/CGRM/releases/tag/v1.3.0)** | [Apache License 2.0](LICENSE)

Language models are good at language and weak at exact arithmetic. They mix up units, guess at uncertainty, and spend thousands of tokens on sums. CGRM splits the work:

- **The model** turns the question into short JSON commands (`assert` and `eval`).
- **CGRM** runs the calculation the same way every time in `float64`, checks SI units and physical limits, and returns the result or an error that says what to fix.

CGRM is the engine. It holds the calculator, the scientific constants and the periodic table, and its program opens no network connections. To use it in a program with a window, get [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab).

> Using 1.2.0 or older? Version 1.3.0 corrects results that were wrong without a warning. The [changelog](CHANGELOG.md) lists them.

---

## Three ways to carry it

### In an app: CGRM-Lab
**[CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab)** is the program for people. It has a window, connects to your local model or to a service, and carries CGRM with the other backpacks inside.

### In your agent
Claude, Cursor and other agents start `cgrm.exe` by themselves. Nobody has to open it.

1. Extract the [ZIP for Windows](https://github.com/Xue-Studios/CGRM/releases/tag/v1.3.0) to a folder that stays, such as `C:\CGRM`.
2. Paste this in the MCP settings of your agent, with your folder. Write each `\` twice.

```json
{
  "mcpServers": {
    "cgrm": {
      "command": "C:\\CGRM\\cgrm.exe",
      "args": ["mcp"]
    }
  }
}
```

An agent that runs commands can use the skill [`cgrm-verifier`](skills/cgrm-verifier/SKILL.md) instead, with one call for each question:

```bash
cgrm exec '[{"op":"assert","s":"L","r":"len","o":145,"err":0.4,"unit":"cm"},{"op":"eval","code":"2*pi*sqrt(L/g_0)"}]'
# -> value: 2.416036726 s, err_rss: ±0.003332 s, unit: "s" (in 0.09 ms)
```

On Windows, that line works in PowerShell 7. The older Windows PowerShell 5.1 removes the inner quotes. In Command Prompt, use double quotes outside and `\"` inside.

### In your browser
Ask the same model twice, alone and with CGRM, at **[cgrm.xuestudios.com/cgrm/#arena](https://cgrm.xuestudios.com/cgrm/#arena)**.

---

## What CGRM Verifies

| Capability | Example | What CGRM Guarantees |
| :--- | :--- | :--- |
| **SI Dimensional Analysis** | `L = 145 cm`, `2*pi*sqrt(L/g_0)` → **`s`** | Converts prefixes/units (`cm`, `nm`, `degC → K`, `eV → J`) and blocks `m + s` or `exp(m)` with `ERR_DIMENSION_MISMATCH`. |
| **Error Propagation** | `L = 145 ± 0.4 cm` | Exact derivatives (`Cl(0,0,1)` dual numbers) give `partials`, `err_rss`, `err_max` and `error_budget`. Where the formula bends within the `err`, CGRM recalculates it over that range and says so. [How far to trust `err`](#how-far-to-trust-err). |
| **CODATA 2022 Constants** | `h_planck * c_0 / lam` | 17 built-in SI constants (`c_0`, `h_planck`, `R_gas`, `k_B`, `G_grav`, `g_0`, `N_A`, `e_charge`, ...) with official uncertainties. |
| **IUPAC Periodic Table** | `sqrt(3 * R_gas * T / molar_mass(N2))` | All 118 elements built-in; parses nested formulas like `molar_mass("Ca(OH)2")` into SI `kg/mol`. |
| **Physical Guardrails** | `T = -300 degC` | Rejects impossible states (`T < 0 K`) with `ERR_PHYSICAL_BOUND` before computation. |
| **Dual Solvers & Calculus** | `solve(x - 0.2*sin(x) - 1, x, 1)` | Exact-derivative Newton-Raphson `solve()` and 16-point composite Gauss-Legendre `integrate()`, which refines until about 10 digits hold and refuses if they never do. A peak in the middle that is narrower than about 1/250 of the interval can go unseen, so split the interval there. |
| **Data, Fits & Tests** | `f = fit_line(x, y)` → **`f_slope`** | Lists of up to 512 values with a unit: mean, deviation, line, polynomial and curve fits with the error of each parameter, and t, chi-square and ANOVA tests. |
| **32-Bit Bitwise & Loops** | `rotr32`, `add_mod32`, `repeat: 64` | Executes full 64-round FIPS 180-4 `SHA-256("abc")` bit-for-bit in `11.1 ms` with $O(1)$ LLM tokens. |

### How far to trust `err`

`err` is a standard uncertainty: one standard deviation, with inputs that are normal and independent of each other.

- **Sums, and any formula that is nearly straight within the `err`:** `err_rss` comes from the derivatives, as in the [GUM](https://www.bipm.org/en/committees/jc/jcgm/publications). It is exact for sums and differences.
- **A formula that bends within the `err`,** such as `x**2` at `0 ± 0.5`: the derivatives would say ±0. CGRM recalculates the formula at up to 16381 fixed points of the range, so the same question always gives the same answer. `err_rss` is then within about 2% of the true standard deviation, a note says how it was calculated, and `nonlinear` adds the mean and the interval that holds 95% of the results.
- **Fits:** each point weighs `1/err**2` with that same `err`, so `fit_line(t, log(N))` takes the readings as they are. An `err` that all the points share, such as that of a constant, doesn't change the weights and does reach the results.
- **A result that can be extreme,** such as `1/x` when `x` may be near zero: a `WARNING` note says that a standard deviation means little, and `err_rss` is half of the interval that holds 68% of the results.
- **No useful `err`:** the answer is `ERR_DOMAIN` if the formula has no result one `err` away from an input, or if its value is outside that 68% interval. Where it has none for a small part of the range, such as the logarithm of 2 ± 1.4 counts, a `WARNING` note gives the share.

---

## Benchmarks

Same model, same question, with and without CGRM. Three cases from the first test, all with Qwen3.5-9B run locally:

| Question | Right answer | Alone | With CGRM |
| :--- | :--- | :--- | :--- |
| Someone says that 73 × 89 + 14 is 6,510. Is it? | 6,511 | Agreed (wrong) | No, 6,511 (right) |
| Is 17.4 × 8.9 more than 155? | No, it is 154.86 | Yes (wrong) | No (right) |
| What is the energy of 84.5 kg moving at 27.3 m/s, 18.4 m above the ground? | 46,735.88 J | Cut off at 450 tokens (not counted) | No answer: the model wrote a command that CGRM could not read (failed) |

**The full test needs to be repeated.** The first one asked 20 questions to three models. Its totals aren't here because it cut some of the lone answers off at 450 tokens and may have misread others written as fractions. The [website](https://cgrm.xuestudios.com/#benchmarks) lists the 20 runs one by one, and [`benchmarks/`](benchmarks/) has the new test, which hasn’t been run with these models yet.

**Speed.** The example above took 0.09 ms in the Windows program. The 20 runs used the Python version, which took between 13 and 132 ms per question, plus the time of the model.

**SHA-256.** Alone, DeepSeek v4.1 Flash and MiMo v2.6 Flash ran out of time at 90 s on the 64 rounds of `SHA-256("abc")`. With `repeat: 64`, both got the right hash (`ba7816bf...f20015ad`), in 3,874 and 1,151 tokens.

**A small model trained to use CGRM.** [CGRM-Sci-LoRA](https://huggingface.co/XueStudios/CGRM-Sci-LoRA) teaches `Qwen2.5-3B-Instruct` the command format. With it, 16 of 20 results were right. Without it, none were. The base model was asked for commands without being shown their format, and the questions had the wording of the training ones with other numbers, so this measures how well the format was learned.

---

## More detail

<details>
<summary><strong>1. Inside your own app</strong></summary>

`cgrm-rs` is a Rust library. CGRM-Lab uses it this way, with no other program:

```rust
use cgrm::{engine::CgrmEngine, model::CgrmModel};

let mut engine = CgrmEngine::new(CgrmModel::new(16));
let result = engine.execute_json(r#"{"op":"eval","code":"2 + 2"}"#);
```

`cgrm::blocks` says whether a question needs CGRM, and runs the commands that a model writes between `<cgrm>` and `</cgrm>`. `cgrm::guide` has the instructions for the model.

</details>

<details>
<summary><strong>2. Python package and tests</strong></summary>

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

</details>

<details>
<summary><strong>4. Repository Layout</strong></summary>

| Path | Description |
| :--- | :--- |
| `cgrm-rs/` | The engine as a Rust library (`cgrm`), and the small program that agents start (`mcp`, `exec`). |
| `src/cgrm/` | Python reference implementation (`science.py`, `dual.py`, `dsl.py`, `engine.py`, `schema.py`, `model.py`, `mcp_server.py`). |
| `skills/cgrm-verifier/` | Ready-to-install Agent Skill (`SKILL.md`). |
| `docs/` & `worker/` | Website, in-browser calculator, and the live comparison. |
| `benchmarks/` & `tests/` | Benchmark scripts and automated tests. |

</details>

---

## The CGRM family

| | Project | What it does |
| :---: | :--- | :--- |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/canvas-logo-dark.svg" /><img src="docs/assets/canvas-logo.svg" alt="" width="40" height="40" /></picture> | [CGRM-Canvas](https://github.com/Xue-Studios/CGRM-Canvas) | Plots of data, and pictures from formulas, like the plate above. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/lab-logo-dark.svg" /><img src="docs/assets/lab-logo.svg" alt="" width="40" height="40" /></picture> | [CGRM-Lab](https://github.com/Xue-Studios/CGRM-Lab) | A desktop app to try models with CGRM. |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sci-lora-logo-dark.svg" /><img src="docs/assets/sci-lora-logo.svg" alt="" width="40" height="40" /></picture> | [CGRM-Sci-LoRA](https://github.com/Xue-Studios/CGRM-Sci-LoRA) | A small model trained to write CGRM commands. |

---

## License & Governance

[Apache License 2.0](LICENSE) · [Notice](NOTICE) · [Security Policy](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)

Versions 1.2.0 and older were published under the MIT License, and stay under it.

CGRM stands for Clifford Geometric Relational Model. By [Xue Studios](https://xuestudios.com/).
