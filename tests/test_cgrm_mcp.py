import asyncio
import json

from cgrm.mcp_server import create_server


def _call_tool_text(server, name: str, arguments: dict) -> str:
    res = asyncio.run(server.call_tool(name, arguments))
    # MCPServer.call_tool returns CallToolResult or list[ContentBlock] depending on version
    content = res.content if hasattr(res, "content") else res
    if isinstance(content, tuple):
        content = content[0]
    return content[0].text


def test_mcp_server_registers_four_tools():
    server, _ = create_server(weights_path=None)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {"cgrm_assert", "cgrm_query", "cgrm_eval", "cgrm_state"}


def test_mcp_tools_end_to_end_roundtrip():
    server, _ = create_server(weights_path=None)

    r_assert = json.loads(
        _call_tool_text(server, "cgrm_assert", {"s": "fuego", "r": "Causes", "o": "vapor", "w": 1.0})
    )
    assert r_assert["ok"] is True

    r_scalar = json.loads(
        _call_tool_text(server, "cgrm_assert", {"s": "velocidad", "r": "value", "o": 10.5})
    )
    assert r_scalar["ok"] is True

    r_query = json.loads(
        _call_tool_text(server, "cgrm_query", {"s": "fuego", "r": "Causes", "o": "?", "top_k": 3})
    )
    assert r_query["ok"] is True
    assert any(m["o"] == "vapor" for m in r_query["matches"])

    r_eval = json.loads(
        _call_tool_text(
            server,
            "cgrm_eval",
            {
                "expr": {
                    "t": "bin",
                    "op": "mul",
                    "a": {"t": "var", "name": "velocidad"},
                    "b": {"t": "num", "v": 2.0},
                }
            },
        )
    )
    assert r_eval["ok"] is True
    assert r_eval["value"] == 21.0

    r_stats = json.loads(_call_tool_text(server, "cgrm_state", {"action": "stats"}))
    assert r_stats["ok"] is True
    assert r_stats["scalar_count"] == 1

    r_clear = json.loads(_call_tool_text(server, "cgrm_state", {"action": "clear"}))
    assert r_clear["ok"] is True


def test_mcp_tools_return_llm_error_string_on_invalid_input():
    server, _ = create_server(weights_path=None)

    err_q = _call_tool_text(server, "cgrm_query", {"s": "entidad_inexistente", "r": "?", "o": "?"})
    assert err_q.startswith("ERR_UNKNOWN_ENTITY:")

    err_e = _call_tool_text(
        server,
        "cgrm_eval",
        {"expr": {"t": "bin", "op": "div", "a": {"t": "num", "v": 1}, "b": {"t": "num", "v": 0}}},
    )
    assert err_e.startswith("ERR_DOMAIN:")


def test_mcp_server_no_stdout_pollution_on_init(capsys):
    create_server(weights_path=None)
    captured = capsys.readouterr()
    assert captured.out == ""


def test_mcp_assert_accepts_a_unit():
    server, _ = create_server(weights_path=None)
    length = json.loads(
        _call_tool_text(server, "cgrm_assert", {"s": "L", "r": "len", "o": 145, "err": 0.4, "unit": "cm"})
    )
    assert (length["value"], length["unit"]) == (1.45, "m")
    period = json.loads(_call_tool_text(server, "cgrm_eval", {"code": "2*pi*sqrt(L/g_0)"}))
    assert period["unit"] == "s"
    bad = _call_tool_text(server, "cgrm_eval", {"code": "L + 1"})
    assert bad.startswith("ERR_DIMENSION_MISMATCH")


def test_mcp_descriptions_explain_units_and_names():
    server, _ = create_server(weights_path=None)
    text = {t.name: t.description for t in asyncio.run(server.list_tools())}["cgrm_assert"]
    assert "delta_degC" in text
    assert "case-sensitive" in text


def test_mcp_assert_accepts_a_list_and_eval_fits_it():
    server, _ = create_server(weights_path=None)
    _call_tool_text(server, "cgrm_assert", {"s": "t", "r": "time", "o": [1, 2, 3, 4], "unit": "s"})
    stored = json.loads(
        _call_tool_text(
            server, "cgrm_assert", {"s": "d", "r": "distance", "o": [2.0, 4.1, 5.9, 8.0], "err": [0.1, 0.1, 0.2, 0.2], "unit": "m"}
        )
    )
    assert (stored["kind"], stored["n"]) == ("list", 4)
    fit = json.loads(_call_tool_text(server, "cgrm_eval", {"code": "f = fit_line(t, d)"}))
    assert fit["bound_vars"]["f_slope"]["unit"] == "m/s"
    assert any("1/err**2" in note for note in fit["notes"])


def test_mcp_descriptions_explain_the_functions():
    server, _ = create_server(weights_path=None)
    tools = {t.name: t.description for t in asyncio.run(server.list_tools())}
    for word in ("asin", "radians", "fit_line", "stdev", "t_test", "notes"):
        assert word in tools["cgrm_eval"], word
    assert "512" in tools["cgrm_assert"]
