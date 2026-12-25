"""Official MCP server (stdio) exposing CGRM's 4-primitive algebraic/relational coprocessor."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal, Union

import torch

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

# MCP stdio transport reserves stdout exclusively for JSON-RPC frames.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="[cgrm-mcp] %(levelname)s: %(message)s",
)
logger = logging.getLogger("cgrm_mcp_server")


def _format_result(result: dict[str, Any]) -> str:
    if not result.get("ok", False):
        return str(result.get("error", "ERR_DOMAIN: Unknown execution failure."))
    return json.dumps(result, ensure_ascii=False)


def create_server(weights_path: str | Path | None = None) -> tuple[MCPServer, CGRMEngine]:
    """Build a configured MCPServer and its backing CGRMEngine."""
    model = CGRMCompleteModel(dim=128)
    if weights_path is not None:
        p = Path(weights_path)
        if p.exists():
            logger.info("Loading CGRM checkpoint from %s", p)
            ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
            model.load_brain(ckpt)
            logger.info("Loaded vault=%d, rotors=%d, dim=%d", len(model.vault), len(model.rotors), model.dim)
        else:
            logger.warning("Checkpoint %s not found; starting with empty vault.", p)

    engine = CGRMEngine(model)
    mcp = MCPServer("cgrm")

    @mcp.tool()
    def cgrm_assert(s: str, r: str, o: Union[bool, str, float], w: float = 1.0, err: float | None = None) -> str:
        """Assert a relational triple (s, r, o) into float64 Sherman-Morrison memory, or bind a float64 scalar (optionally with measurement uncertainty err for Cl(0,0,1) error propagation)."""
        payload: dict[str, Any] = {"op": "assert", "s": s, "r": r, "o": o, "w": w}
        if err is not None:
            payload["err"] = err
        return _format_result(engine.execute_json(json.dumps(payload, ensure_ascii=False)))

    @mcp.tool()
    def cgrm_query(s: str, r: str, o: str, top_k: Union[bool, int] = 3) -> str:
        """Query CGRM memory (axioms, scalars, Sherman-Morrison, Clifford rotors). Use '?' for 1 or 2 unknown terms."""
        payload = {"op": "query", "s": s, "r": r, "o": o, "top_k": top_k}
        return _format_result(engine.execute_json(json.dumps(payload, ensure_ascii=False)))

    @mcp.tool()
    def cgrm_eval(expr: dict[str, Any], trace: bool = False, bind: str | None = None) -> str:
        """Evaluate an exact float64 (or Cl(0,0,1) dual) AST expression. Set trace=True for a step-by-step trace, or bind='<var>' to save the scalar/dual result into memory for later steps.

        Use scalar ops (add, sub, mul, div, pow, sqrt, sin, cos, exp, log) for arithmetic on numbers/scalar variables;
        use Clifford ops (dot, wedge, geo, rev) ONLY for geometric operations between concept vectors.

        Nodes:
          - {"t": "num", "v": float}
          - {"t": "var", "name": str}
          - {"t": "un", "op": "neg"|"not"|"abs"|"inv"|"rev"|"sqrt"|"sin"|"cos"|"exp"|"log"|"bit_not", "a": expr}
          - {"t": "bin", "op": "add"|"sub"|"mul"|"div"|"pow"|"geo"|"wedge"|"dot"|"and"|"or"|"eq"|"lt"|"gt"|"bit_xor"|"bit_and"|"bit_or"|"rotr32"|"add_mod32", "a": expr, "b": expr}
        """
        payload: dict[str, Any] = {"op": "eval", "expr": expr}
        if trace:
            payload["trace"] = True
        if bind is not None:
            payload["bind"] = bind
        return _format_result(engine.execute_json(json.dumps(payload, ensure_ascii=False)))

    @mcp.tool()
    def cgrm_state(action: Literal["list_entities", "clear", "stats", "verify"]) -> str:
        """Inspect CGRM memory stats/entities, verify byte-exact Sherman-Morrison replay, or clear dynamic session state."""
        payload = {"op": "state", "action": action}
        return _format_result(engine.execute_json(json.dumps(payload, ensure_ascii=False)))

    return mcp, engine


def resolve_weights_path() -> Path | None:
    """Resolve checkpoint path from CGRM_WEIGHTS_PATH (empty string disables loading)."""
    if "CGRM_WEIGHTS_PATH" in os.environ:
        raw = os.environ["CGRM_WEIGHTS_PATH"].strip()
        return Path(raw) if raw else None
    cwd_candidate = Path.cwd() / "cgrm_brain_weights.pt"
    if cwd_candidate.exists():
        return cwd_candidate
    return Path(__file__).resolve().parent.parent.parent / "cgrm_brain_weights.pt"


def main() -> None:
    server, _ = create_server(weights_path=resolve_weights_path())
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
