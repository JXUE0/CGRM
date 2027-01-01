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
    def cgrm_assert(
        s: str,
        r: str,
        o: Union[bool, str, float, list[float]],
        w: float = 1.0,
        err: Union[float, list[float], None] = None,
        unit: str | None = None,
    ) -> str:
        """Assert a relational triple (s, r, o) into float64 Sherman-Morrison memory, or bind a float64 scalar when o is numeric.

        A scalar takes an optional SI unit ('cm', 'kg', 'm/s^2', 'eV') and measurement uncertainty err, in the same unit.
        For data, o is a list of up to 512 numbers that share the unit, and err is one number or one per value.
        Variable names are case-sensitive: M and m are two variables.
        'degC' and 'K' are absolute temperatures; for a change in temperature use 'delta_degC' or 'delta_K'.
        """
        payload: dict[str, Any] = {"op": "assert", "s": s, "r": r, "o": o, "w": w}
        if err is not None:
            payload["err"] = err
        if unit is not None:
            payload["unit"] = unit
        return _format_result(engine.execute_json(json.dumps(payload, ensure_ascii=False)))

    @mcp.tool()
    def cgrm_query(s: str, r: str, o: str, top_k: Union[bool, int] = 3) -> str:
        """Query CGRM memory (axioms, scalars, Sherman-Morrison, Clifford rotors). Use '?' for 1 or 2 unknown terms."""
        payload = {"op": "query", "s": s, "r": r, "o": o, "top_k": top_k}
        return _format_result(engine.execute_json(json.dumps(payload, ensure_ascii=False)))

    @mcp.tool()
    def cgrm_eval(
        expr: dict[str, Any] | None = None,
        code: str | None = None,
        trace: bool = False,
        bind: str | None = None,
        repeat: int = 1,
    ) -> str:
        """Evaluate an exact float64 / Cl(0,0,1) dual / u32 bitwise expression via JSON AST ('expr') OR compact DSL ('code', with optional bounded 'repeat' 1..1024).

        Write each variable name exactly as it was declared: names are case-sensitive.
        With repeat > 1, 'i' is the loop counter.
        Functions: sqrt, exp, log (natural), log10, sin, cos, tan, asin, acos, atan, atan2(y, x), sinh, cosh, tanh,
        asinh, acosh, atanh, gamma, erf, erfc, abs, min, max, molar_mass(H2O), solve(expr, var, x0), integrate(expr, var, a, b). Angles are in radians.
        Lists of data: len, sum, mean, median, stdev and variance (sample), pstdev and pvariance (population), sem(x), x[0], and 2*x or x*y value by value.
        Fits: f = fit_line(x, y) creates f_slope and f_intercept; f = fit_poly(x, y, 2) creates f_c0, f_c1, f_c2; f = fit_curve(y, A*exp(-k*x), A=1, k=0.1) needs starting values and creates f_A and f_k. An err on y weighs the points.
        Tests give p: t_test(a, b), t_test(a, mean), t_test_pooled, t_test_paired, chi2_test(observed, expected), anova(a, b, c).
        Known laws: law(pendulum, g, L=L, T=T) solves a law of the library for g, and law(pendulum, g, f) takes it from the line f = fit_line(L, T**2). Prefer it to writing the formula. law("pendulum period") without values says which laws are near those words, with their symbols.
        'notes' in the result says what it assumes: report it.
        'nonlinear' appears when the formula bends within the err of its inputs: report its interval_95 instead of value ± err_rss.

        Compact DSL example:
          code="s1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25); t1 = add_mod32(h, s1, ch, k[i], w[i])", repeat=64
        """
        payload: dict[str, Any] = {"op": "eval"}
        if expr is not None:
            payload["expr"] = expr
        if code is not None:
            payload["code"] = code
        if trace:
            payload["trace"] = True
        if bind is not None:
            payload["bind"] = bind
        if repeat != 1:
            payload["repeat"] = repeat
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
