# Contributing to CGRM

Thank you for your interest in contributing to **CGRM (Clifford Geometric Relational Model)**.

## Development Setup

### Python Core & MCP Server
```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest tests/ -v
```

### Native Rust Core (`cgrm-rs`)
```bash
cd cgrm-rs
cargo test
cargo build --release
```

## Contract Parity Rules

CGRM maintains a single canonical 4-primitive contract (`assert`, `query`, `eval`, `state`) across three implementations. Any change to commands, operators, error codes, or lexical rules **must** stay in sync across:

1. `src/cgrm/schema.py` (Pydantic v2 contract + `difflib` hints)
2. `src/cgrm/cgrm.gbnf` (1:1 GBNF grammar for `llama.cpp` constrained decoding)
3. `cgrm-rs/src/schema.rs` (native Rust `serde` schema + hints)

The library of laws is one file, kept twice: `src/cgrm/laws.json` and `cgrm-rs/src/laws.json`. [LAWS.md](LAWS.md#adding-a-law) says what a new law needs.

## Numerical & Determinism Standards

- All dynamic memory updates (`W_fast_64`, `P_inv_64`) and AST evaluations must remain **IEEE-754 `float64`**.
- Never introduce `eval()`, `exec()`, or unsafe pickle loading (`weights_only=False`).
- Every bug fix or new operator requires deterministic unit tests in `tests/` (and `cgrm-rs/src/` when touching the Rust core).
- Keep `state(verify)` byte-exact: any change to Sherman-Morrison updates must preserve `SHA-256` replay determinism.

## Pull Request Process

1. Fork the repository and create a topic branch (`feat/...`, `fix/...`, `docs/...`).
2. Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
3. Ensure both `pytest tests/ -v` and `cargo test --manifest-path cgrm-rs/Cargo.toml` pass cleanly.
4. Do not commit large binary checkpoints (`*.pt`, `*.bin`, `*.csv.gz`, `cgrm_meta.json`, or `cgrm-rs/target/`).
5. Open a Pull Request using the repository PR template describing the change and verification steps.
