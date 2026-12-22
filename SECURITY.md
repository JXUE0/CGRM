# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `1.0.x` (Python + `cgrm-rs`) | Yes |
| `< 1.0.0` | No |

## Security Architecture & Guarantees

CGRM is designed as a deterministic, untrusted-input-safe verifier coprocessor for LLMs:

- **No arbitrary code execution:** AST expressions (`eval`) are validated against a strict typed schema (`src/cgrm/schema.py` / `cgrm-rs/src/schema.rs`) and evaluated by a closed recursive interpreter — never Python `eval()` or `exec()`.
- **Safe checkpoint deserialization:** The Python MCP server and CLI load PyTorch weights exclusively with `torch.load(..., weights_only=True)`. The native Rust core (`cgrm-rs`) reads a pickle-free binary format (`cgrm_vault.bin` + `cgrm_meta.json`).
- **Strict schema boundaries:** Extra JSON fields are rejected (`extra="forbid"` / `#[serde(deny_unknown_fields)]`), numeric/boolean type confusion is blocked, and non-finite `NaN`/`Inf` outputs are caught before returning to the LLM.
- **State tamper detection:** `state(verify)` performs a Boros-style byte-exact `SHA-256` replay of the `float64` Sherman-Morrison state from the assertion log, detecting even a single-bit flip in memory.
- **MCP `stdio` isolation:** All server logs are routed exclusively to `stderr` so `stdout` carries only valid JSON-RPC frames.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities via one of the following channels:

1. **GitHub Private Vulnerability Reporting** (preferred): Open a draft advisory in the repository's **Security → Advisories** tab.
2. **Email:** Send a report to `security@xuestudios.com` with:
   - Affected component (`cgrm-rs`, `cgrm_mcp_server.py`, `cgrm_engine.py`, `cgrm_schema.py`, or `docs/`).
   - Minimal reproduction steps or failing JSON payload.
   - Impact assessment (e.g., crash/DoS, schema bypass, state corruption, deserialization issue).

We aim to acknowledge reports within **72 hours** and publish a coordinated fix and advisory once verified.
