"""Tests for Cl(0,0,1) multi-variable dual numbers, exact AD, and Error Theory propagation."""
import asyncio
import json
import math

from cgrm.engine import CGRMEngine
from cgrm.mcp_server import create_server
from cgrm.model import CGRMCompleteModel


def _make_engine() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=32))


def test_ohms_law_power_error_propagation():
    """P = V^2 / R with V = 12.0 +/- 0.1, R = 4.0 +/- 0.05."""
    eng = _make_engine()
    r1 = eng.execute_json(json.dumps({"op": "assert", "s": "v", "r": "value", "o": 12.0, "err": 0.1}))
    r2 = eng.execute_json(json.dumps({"op": "assert", "s": "r", "r": "value", "o": 4.0, "err": 0.05}))
    assert r1["ok"] and r1["err"] == 0.1
    assert r2["ok"] and r2["err"] == 0.05

    res = eng.execute_json(json.dumps({
        "op": "eval",
        "expr": {
            "t": "bin", "op": "div",
            "a": {"t": "bin", "op": "pow", "a": {"t": "var", "name": "v"}, "b": {"t": "num", "v": 2}},
            "b": {"t": "var", "name": "r"},
        },
    }))
    assert res["ok"] is True
    assert res["kind"] == "dual"
    assert math.isclose(res["value"], 36.0, rel_tol=1e-14)

    # Analytical partials: dP/dV = 2V/R = 6.0, dP/dR = -V^2/R^2 = -9.0
    assert math.isclose(res["partials"]["v"], 6.0, rel_tol=1e-14)
    assert math.isclose(res["partials"]["r"], -9.0, rel_tol=1e-14)

    expected_rss = math.sqrt((6.0 * 0.1) ** 2 + (9.0 * 0.05) ** 2)
    expected_max = 6.0 * 0.1 + 9.0 * 0.05
    assert math.isclose(res["err_rss"], expected_rss, rel_tol=1e-14)
    assert math.isclose(res["err_max"], expected_max, rel_tol=1e-14)
    assert math.isclose(res["rel_err"], expected_rss / 36.0, rel_tol=1e-14)
    # Voltage contributes 0.6 W > resistance 0.45 W
    assert res["error_budget"]["v"] > res["error_budget"]["r"]


def test_pendulum_period_with_sqrt():
    """T = 2*pi*sqrt(L/g) with L = 1.0 +/- 0.002 m, g = 9.81 +/- 0.01 m/s^2."""
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "l", "r": "value", "o": 1.0, "err": 0.002}))
    eng.execute_json(json.dumps({"op": "assert", "s": "g", "r": "value", "o": 9.81, "err": 0.01}))

    res = eng.execute_json(json.dumps({
        "op": "eval",
        "expr": {
            "t": "bin", "op": "mul",
            "a": {"t": "num", "v": 2.0 * math.pi},
            "b": {
                "t": "un", "op": "sqrt",
                "a": {"t": "bin", "op": "div", "a": {"t": "var", "name": "l"}, "b": {"t": "var", "name": "g"}},
            },
        },
    }))
    assert res["ok"] is True and res["kind"] == "dual"
    t_exact = 2.0 * math.pi * math.sqrt(1.0 / 9.81)
    dT_dL = t_exact / (2.0 * 1.0)
    dT_dg = -t_exact / (2.0 * 9.81)
    assert math.isclose(res["value"], t_exact, rel_tol=1e-14)
    assert math.isclose(res["partials"]["l"], dT_dL, rel_tol=1e-14)
    assert math.isclose(res["partials"]["g"], dT_dg, rel_tol=1e-14)
    assert math.isclose(res["err_rss"], math.sqrt((dT_dL * 0.002) ** 2 + (dT_dg * 0.01) ** 2), rel_tol=1e-14)


def test_transcendental_sin_cos_exp_log_derivatives():
    """Verify exact derivatives of exp(-lambda * t) * sin(theta) + log(alpha)."""
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "t", "r": "value", "o": 2.0, "err": 0.01}))
    eng.execute_json(json.dumps({"op": "assert", "s": "theta", "r": "value", "o": 0.7, "err": 0.005}))
    eng.execute_json(json.dumps({"op": "assert", "s": "alpha", "r": "value", "o": 3.5, "err": 0.02}))

    res = eng.execute_json(json.dumps({
        "op": "eval",
        "expr": {
            "t": "bin", "op": "add",
            "a": {
                "t": "bin", "op": "mul",
                "a": {"t": "un", "op": "exp", "a": {"t": "un", "op": "neg", "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 0.5}, "b": {"t": "var", "name": "t"}}}},
                "b": {"t": "un", "op": "sin", "a": {"t": "var", "name": "theta"}},
            },
            "b": {"t": "un", "op": "log", "a": {"t": "var", "name": "alpha"}},
        },
    }))
    assert res["ok"] is True and res["kind"] == "dual"
    assert math.isclose(res["value"], math.exp(-1.0) * math.sin(0.7) + math.log(3.5), rel_tol=1e-14)
    assert math.isclose(res["partials"]["t"], -0.5 * math.exp(-1.0) * math.sin(0.7), rel_tol=1e-14)
    assert math.isclose(res["partials"]["theta"], math.exp(-1.0) * math.cos(0.7), rel_tol=1e-14)
    assert math.isclose(res["partials"]["alpha"], 1.0 / 3.5, rel_tol=1e-14)


def test_correlated_self_cancellation_eliminates_error():
    """(x - x) with uncertain x must cancel to exact 0 +/- 0 (unlike naive interval arithmetic)."""
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "x", "r": "value", "o": 10.0, "err": 0.5}))
    res = eng.execute_json(json.dumps({
        "op": "eval",
        "expr": {"t": "bin", "op": "sub", "a": {"t": "var", "name": "x"}, "b": {"t": "var", "name": "x"}},
    }))
    assert res["ok"] is True
    assert res["value"] == 0.0
    assert res["err_rss"] == 0.0
    assert res["err_max"] == 0.0
    assert res["partials"] == {}


def test_variable_exponent_dual_pow():
    """a^b where both a and b are uncertain."""
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "a", "r": "value", "o": 2.5, "err": 0.05}))
    eng.execute_json(json.dumps({"op": "assert", "s": "b", "r": "value", "o": 3.0, "err": 0.02}))
    res = eng.execute_json(json.dumps({
        "op": "eval",
        "expr": {"t": "bin", "op": "pow", "a": {"t": "var", "name": "a"}, "b": {"t": "var", "name": "b"}},
    }))
    assert res["ok"] is True and res["kind"] == "dual"
    val = 2.5 ** 3.0
    assert math.isclose(res["value"], val, rel_tol=1e-14)
    assert math.isclose(res["partials"]["a"], 3.0 * (2.5 ** 2.0), rel_tol=1e-14)
    assert math.isclose(res["partials"]["b"], val * math.log(2.5), rel_tol=1e-14)


def test_error_guardrails_and_clear_semantics():
    eng = _make_engine()

    # err on relational triple must fail with ERR_DOMAIN
    bad_rel = eng.execute_json(json.dumps({"op": "assert", "s": "agua", "r": "Causes", "o": "vapor", "err": 0.1}))
    assert bad_rel["ok"] is False and bad_rel["code"] == "ERR_DOMAIN"

    # negative err must fail with ERR_SYNTAX
    bad_neg = eng.execute_json(json.dumps({"op": "assert", "s": "x", "r": "value", "o": 5.0, "err": -0.1}))
    assert bad_neg["ok"] is False and bad_neg["code"] == "ERR_SYNTAX"

    # sqrt of negative number fails cleanly
    bad_sqrt = eng.execute_json(json.dumps({"op": "eval", "expr": {"t": "un", "op": "sqrt", "a": {"t": "num", "v": -4.0}}}))
    assert bad_sqrt["ok"] is False and bad_sqrt["code"] == "ERR_DOMAIN"

    # Re-asserting without err reverts variable to exact scalar
    eng.execute_json(json.dumps({"op": "assert", "s": "x", "r": "value", "o": 5.0, "err": 0.2}))
    r_dual = eng.execute_json(json.dumps({"op": "eval", "expr": {"t": "var", "name": "x"}}))
    assert r_dual["kind"] == "dual"

    eng.execute_json(json.dumps({"op": "assert", "s": "x", "r": "value", "o": 5.0}))
    r_exact = eng.execute_json(json.dumps({"op": "eval", "expr": {"t": "var", "name": "x"}}))
    assert r_exact["kind"] == "scalar" and r_exact["value"] == 5.0

    # state(clear) clears scalar_err_store
    eng.execute_json(json.dumps({"op": "assert", "s": "y", "r": "value", "o": 2.0, "err": 0.1}))
    assert "y" in eng.model.scalar_err_store
    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    assert eng.model.scalar_err_store == {}


def test_mcp_dual_error_roundtrip():
    server, _ = create_server(weights_path=None)

    def _call(name: str, args: dict) -> dict:
        res = asyncio.run(server.call_tool(name, args))
        content = res.content if hasattr(res, "content") else res
        if isinstance(content, tuple):
            content = content[0]
        return json.loads(content[0].text)

    a1 = _call("cgrm_assert", {"s": "m", "r": "value", "o": 2.0, "err": 0.01})
    a2 = _call("cgrm_assert", {"s": "v", "r": "value", "o": 10.0, "err": 0.2})
    assert a1["ok"] and a2["ok"]

    # Kinetic energy E = 0.5 * m * v^2 = 100 J
    e_res = _call("cgrm_eval", {
        "expr": {
            "t": "bin", "op": "mul",
            "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 0.5}, "b": {"t": "var", "name": "m"}},
            "b": {"t": "bin", "op": "pow", "a": {"t": "var", "name": "v"}, "b": {"t": "num", "v": 2}},
        },
        "trace": True,
    })
    assert e_res["ok"] and e_res["kind"] == "dual"
    assert math.isclose(e_res["value"], 100.0, rel_tol=1e-14)
    # dE/dm = 50, dE/dv = 20 -> sigma_E = sqrt((50*0.01)^2 + (20*0.2)^2) = sqrt(0.25 + 16)
    assert math.isclose(e_res["err_rss"], math.sqrt(16.25), rel_tol=1e-14)
    assert "trace" in e_res and len(e_res["trace"]) == 5
    assert e_res["trace"][-1]["path"] == "dual_cl001"


def test_eval_step_by_step_trace_and_numerical_path_selection():
    eng = _make_engine()
    # Default trace=False omits trace key
    no_trace = eng.execute_json(json.dumps({
        "op": "eval",
        "expr": {"t": "bin", "op": "add", "a": {"t": "num", "v": 10}, "b": {"t": "num", "v": 5}},
    }))
    assert no_trace["ok"] and "trace" not in no_trace

    # Moderate magnitude uses Cl(2,0) rotor path
    rotor_res = eng.execute_json(json.dumps({
        "op": "eval",
        "trace": True,
        "expr": {"t": "bin", "op": "add", "a": {"t": "num", "v": 10}, "b": {"t": "num", "v": 5}},
    }))
    assert rotor_res["ok"] and len(rotor_res["trace"]) == 1
    assert rotor_res["trace"][0]["path"] == "rotor_cl20"
    assert rotor_res["trace"][0]["expr"] == "(10 + 5)"

    # Large-magnitude cancellation triggers IEEE-754 float64 fallback path
    fallback_res = eng.execute_json(json.dumps({
        "op": "eval",
        "trace": True,
        "expr": {"t": "bin", "op": "sub", "a": {"t": "num", "v": 1e12}, "b": {"t": "num", "v": 999999999996.0}},
    }))
    assert fallback_res["ok"] and fallback_res["value"] == 4.0
    assert fallback_res["trace"][0]["path"] == "ieee754_f64_fallback"
