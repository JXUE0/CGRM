import asyncio
import importlib
import json
import math
from pathlib import Path

import pytest

from cgrm.mcp_server import create_server

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "cgrm_brain_weights.pt"


def _call_tool_text(server, name: str, arguments: dict) -> str:
    res = asyncio.run(server.call_tool(name, arguments))
    content = res.content if hasattr(res, "content") else res
    if isinstance(content, tuple):
        content = content[0]
    return content[0].text


def test_package_entrypoints_import_cleanly():
    mod_pkg = importlib.import_module("cgrm")
    mod_mcp = importlib.import_module("cgrm.mcp_server")
    mod_hyb = importlib.import_module("cgrm.hybrid")
    assert mod_pkg.GBNF_PATH.exists()
    assert hasattr(mod_mcp, "main")
    assert hasattr(mod_hyb, "main")


@pytest.mark.skipif(not WEIGHTS_PATH.exists(), reason="cgrm_brain_weights.pt not present")
def test_real_checkpoint_mcp_end_to_end():
    mtime_before = WEIGHTS_PATH.stat().st_mtime
    server, engine = create_server(weights_path=WEIGHTS_PATH)

    stats = json.loads(_call_tool_text(server, "cgrm_state", {"action": "stats"}))
    assert stats["ok"] is True
    assert stats["vault_size"] > 1000
    assert stats["rotors_count"] == 10

    # Accent-insensitive query on Spanish vault
    q_agua = json.loads(_call_tool_text(server, "cgrm_query", {"s": "agua", "r": "?", "o": "?", "top_k": 3}))
    assert q_agua["ok"] is True
    assert len(q_agua["matches"]) >= 1

    # Scalar + Clifford eval coexistence
    r_sc = json.loads(_call_tool_text(server, "cgrm_assert", {"s": "velocidad", "r": "value", "o": 9.81}))
    assert r_sc["ok"] is True

    r_mul = json.loads(
        _call_tool_text(
            server,
            "cgrm_eval",
            {
                "expr": {
                    "t": "bin",
                    "op": "mul",
                    "a": {"t": "var", "name": "velocidad"},
                    "b": {"t": "num", "v": 10.0},
                }
            },
        )
    )
    assert r_mul["ok"] is True
    assert math.isclose(r_mul["value"], 98.1, rel_tol=1e-9)

    r_dot = json.loads(
        _call_tool_text(
            server,
            "cgrm_eval",
            {
                "expr": {
                    "t": "bin",
                    "op": "dot",
                    "a": {"t": "var", "name": "agua"},
                    "b": {"t": "var", "name": "fuego"},
                }
            },
        )
    )
    assert r_dot["ok"] is True
    assert -1.0001 <= r_dot["value"] <= 1.0001

    # Clear restores baseline without touching checkpoint file on disk
    r_clear = json.loads(_call_tool_text(server, "cgrm_state", {"action": "clear"}))
    assert r_clear["ok"] is True
    assert engine.model.scalar_store == {}
    assert WEIGHTS_PATH.stat().st_mtime == mtime_before
