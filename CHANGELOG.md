# Changelog

All notable changes to **CGRM** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- **Canonical 4-Primitive Contract (`cgrm_schema.py`, `cgrm.gbnf`):** Pydantic v2 discriminated union (`assert`, `query`, `eval`, `state`), strict `extra="forbid"` validation, Unicode Spanish identifier support, self-correcting `difflib` and AST operator hints, and 1:1 GBNF grammar mirror for constrained decoding.
- **`float64` Sherman-Morrison RLS & Epistemic Guardrails (`cgrm_model.py`, `cgrm_engine.py`):** Exact `float64` associative memory (`W_fast_64`, `P_inv_64`), Layer-0 crystallized ConceptNet antonym conflict blocking, bivector tension checking (`tau > 0.55`), IEEE-754 `float64` cancellation fallback, and Boros-style byte-exact `SHA-256` replay verification (`state(verify)`).
- **MCP `stdio` Server (`cgrm_mcp_server.py`):** Official MCP tools (`cgrm_assert`, `cgrm_query`, `cgrm_eval`, `cgrm_state`) with `weights_only=True` loading and `stderr`-only logging.
- **Native Rust Core (`cgrm-rs/`):** Zero-Python standalone `f64` binary (`cgrm`, ~1.0 MB) with `mcp`, `exec`, and `bench` subcommands, pickle-free binary checkpoint exporter (`export_to_rust.py`), and 37× faster vault loading.
- **Public Landing & Live In-Browser Verifier Lab (`docs/`):** Deployed to [https://cgrm.xuestudios.com/](https://cgrm.xuestudios.com/) with interactive `Float64Array` Verifier Lab, multi-model benchmark charts, and 20-run audit matrix.
- **Distributable Packaging & CI:** PEP 621 `pyproject.toml` (wheel + sdist + CLI entrypoints `cgrm-mcp`, `cgrm-hybrid`, `cgrm-export`), crates.io-ready `cgrm-rs/Cargo.toml`, GitHub Actions CI (`pytest` + `cargo test`), and governance files (`LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`).
