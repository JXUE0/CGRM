import json
import math
import torch
import torch.nn.functional as F

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def _make_engine(dim: int = 32) -> CGRMEngine:
    model = CGRMCompleteModel(dim=dim)
    gen = torch.Generator().manual_seed(99)
    vault = {
        w: F.normalize(torch.randn(dim, generator=gen), dim=0)
        for w in ("agua", "fuego", "vapor", "hielo", "velocidad", "oxígeno")
    }
    # Create a simple orthogonal rotor for Causes
    rotors = {"Causes": torch.eye(dim)}
    axioms = {"agua": [("HasProperty", "líquido")]}
    model.load_brain({"dim": dim, "vault": vault, "rotors": rotors, "axioms_index": axioms})
    return CGRMEngine(model)


def test_assert_and_query_single_and_double_wildcard():
    eng = _make_engine()
    r1 = eng.execute_json(json.dumps({"op": "assert", "s": "fuego", "r": "Causes", "o": "vapor"}))
    assert r1["ok"] is True

    r2 = eng.execute_json(json.dumps({"op": "assert", "s": "velocidad", "r": "value", "o": 9.81}))
    assert r2["ok"] is True

    # o == "?"
    q1 = eng.execute_json(json.dumps({"op": "query", "s": "fuego", "r": "Causes", "o": "?"}))
    assert q1["ok"] is True
    targets = [m["o"] for m in q1["matches"]]
    assert "vapor" in targets

    # r == "?"
    q2 = eng.execute_json(json.dumps({"op": "query", "s": "fuego", "r": "?", "o": "vapor"}))
    assert q2["ok"] is True
    assert any(m["r"] == "Causes" for m in q2["matches"])

    # s == "?"
    q3 = eng.execute_json(json.dumps({"op": "query", "s": "?", "r": "Causes", "o": "vapor"}))
    assert q3["ok"] is True
    assert any(m["s"] == "fuego" for m in q3["matches"])

    # Double wildcard (r == "?", o == "?")
    q4 = eng.execute_json(json.dumps({"op": "query", "s": "velocidad", "r": "?", "o": "?"}))
    assert q4["ok"] is True
    assert any(m["o"] == 9.81 and m["source"] == "scalar" for m in q4["matches"])


def test_eval_scalar_arithmetic_and_logic_float64():
    eng = _make_engine()
    # (450 * 12) + 89 = 5489.0
    expr = {
        "op": "eval",
        "expr": {
            "t": "bin",
            "op": "add",
            "a": {
                "t": "bin",
                "op": "mul",
                "a": {"t": "num", "v": 450},
                "b": {"t": "num", "v": 12},
            },
            "b": {"t": "num", "v": 89},
        },
    }
    res = eng.execute_json(json.dumps(expr))
    assert res["ok"] is True
    assert res["kind"] == "scalar"
    assert math.isclose(res["value"], 5489.0, rel_tol=1e-9)

    # Logic & comparisons
    cmp_expr = {
        "op": "eval",
        "expr": {
            "t": "bin",
            "op": "and",
            "a": {"t": "bin", "op": "lt", "a": {"t": "num", "v": 3}, "b": {"t": "num", "v": 5}},
            "b": {"t": "un", "op": "not", "a": {"t": "bin", "op": "eq", "a": {"t": "num", "v": 2}, "b": {"t": "num", "v": 4}}},
        },
    }
    res_cmp = eng.execute_json(json.dumps(cmp_expr))
    assert res_cmp["ok"] is True
    assert res_cmp["kind"] == "bool"
    assert res_cmp["value"] is True

    # Catastrophic cancellation at 10^12 stays exact to float64 machine precision
    cancel_expr = {
        "op": "eval",
        "expr": {
            "t": "bin",
            "op": "add",
            "a": {
                "t": "bin",
                "op": "sub",
                "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 999983}, "b": {"t": "num", "v": 999979}},
                "b": {"t": "bin", "op": "pow", "a": {"t": "num", "v": 999981}, "b": {"t": "num", "v": 2}},
            },
            "b": {"t": "bin", "op": "div", "a": {"t": "num", "v": 1}, "b": {"t": "num", "v": 7}},
        },
    }
    res_cancel = eng.execute_json(json.dumps(cancel_expr))
    assert res_cancel["ok"] is True
    assert math.isclose(res_cancel["value"], -4.0 + (1.0 / 7.0), rel_tol=1e-12, abs_tol=1e-12)


def test_eval_variable_precedence_scalar_vs_vault():
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "velocidad", "r": "value", "o": 9.81}))

    # Scalar op uses scalar_store
    res_mul = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "bin",
                    "op": "mul",
                    "a": {"t": "var", "name": "velocidad"},
                    "b": {"t": "num", "v": 2.0},
                },
            }
        )
    )
    assert res_mul["ok"] is True
    assert math.isclose(res_mul["value"], 19.62, rel_tol=1e-9)

    # Clifford op uses vault vector
    res_dot = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "bin",
                    "op": "dot",
                    "a": {"t": "var", "name": "velocidad"},
                    "b": {"t": "var", "name": "velocidad"},
                },
            }
        )
    )
    assert res_dot["ok"] is True
    assert math.isclose(res_dot["value"], 1.0, rel_tol=1e-6)


def test_eval_clifford_dot_wedge_geo_rev_and_top_level_vector():
    eng = _make_engine()
    u = eng.model.vec("agua").to(dtype=torch.float64)
    v = eng.model.vec("fuego").to(dtype=torch.float64)
    expected_dot = float((u @ v).item())
    expected_wedge = float(torch.norm(torch.outer(u, v) - torch.outer(v, u)).item() / math.sqrt(2.0))

    r_dot = eng.execute_json(
        json.dumps({"op": "eval", "expr": {"t": "bin", "op": "dot", "a": {"t": "var", "name": "agua"}, "b": {"t": "var", "name": "fuego"}}})
    )
    assert r_dot["ok"] is True
    assert math.isclose(r_dot["value"], expected_dot, rel_tol=1e-6)

    r_wedge = eng.execute_json(
        json.dumps({"op": "eval", "expr": {"t": "bin", "op": "wedge", "a": {"t": "var", "name": "agua"}, "b": {"t": "var", "name": "fuego"}}})
    )
    assert r_wedge["ok"] is True
    assert math.isclose(r_wedge["value"], expected_wedge, rel_tol=1e-6)

    r_geo = eng.execute_json(
        json.dumps({"op": "eval", "expr": {"t": "bin", "op": "geo", "a": {"t": "var", "name": "agua"}, "b": {"t": "var", "name": "fuego"}}})
    )
    assert r_geo["ok"] is True
    assert r_geo["kind"] == "multivector"
    assert r_geo["value"]["reversed"] is False
    assert math.isclose(r_geo["value"]["scalar"], expected_dot, rel_tol=1e-6)

    r_rev_geo = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "un",
                    "op": "rev",
                    "a": {"t": "bin", "op": "geo", "a": {"t": "var", "name": "agua"}, "b": {"t": "var", "name": "fuego"}},
                },
            }
        )
    )
    assert r_rev_geo["ok"] is True
    assert r_rev_geo["kind"] == "multivector"
    assert r_rev_geo["value"]["reversed"] is True

    # Top-level vector returns norm + top_k, never raw 128 floats
    r_vec = eng.execute_json(
        json.dumps({"op": "eval", "expr": {"t": "bin", "op": "add", "a": {"t": "var", "name": "agua"}, "b": {"t": "var", "name": "fuego"}}})
    )
    assert r_vec["ok"] is True
    assert r_vec["kind"] == "vector"
    assert "norm" in r_vec["value"]
    assert 1 <= len(r_vec["value"]["top_k"]) <= 3


def test_eval_domain_errors():
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "solo_escalar", "r": "value", "o": 5.0}))

    bad_cases = [
        {"t": "bin", "op": "div", "a": {"t": "num", "v": 1}, "b": {"t": "num", "v": 0}},
        {"t": "un", "op": "inv", "a": {"t": "num", "v": 0}},
        {"t": "bin", "op": "pow", "a": {"t": "num", "v": -1}, "b": {"t": "num", "v": 0.5}},
        {
            "t": "bin",
            "op": "add",
            "a": {"t": "bin", "op": "geo", "a": {"t": "var", "name": "agua"}, "b": {"t": "var", "name": "fuego"}},
            "b": {"t": "num", "v": 1},
        },
        {"t": "bin", "op": "dot", "a": {"t": "var", "name": "solo_escalar"}, "b": {"t": "var", "name": "agua"}},
    ]
    for expr in bad_cases:
        res = eng.execute_json(json.dumps({"op": "eval", "expr": expr}))
        assert res["ok"] is False
        assert res["code"] == "ERR_DOMAIN"
        assert "ERR_DOMAIN:" in res["error"]


def test_state_stats_list_entities_and_clear():
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "masa", "r": "value", "o": 12.0}))
    eng.execute_json(json.dumps({"op": "assert", "s": "criptonita", "r": "Causes", "o": "debilidad"}))

    st = eng.execute_json(json.dumps({"op": "state", "action": "stats"}))
    assert st["ok"] is True
    assert st["scalar_count"] == 1
    assert st["dynamic_triples_count"] == 1

    le = eng.execute_json(json.dumps({"op": "state", "action": "list_entities"}))
    assert le["ok"] is True
    assert "masa" in le["scalars"]
    assert "criptonita" in le["session_entities"]
    assert len(le["vault_sample"]) <= 50

    cl = eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    assert cl["ok"] is True

    # After clear, session entities are unknown
    q_after = eng.execute_json(json.dumps({"op": "query", "s": "criptonita", "r": "?", "o": "?"}))
    assert q_after["ok"] is False
    assert q_after["code"] == "ERR_UNKNOWN_ENTITY"
