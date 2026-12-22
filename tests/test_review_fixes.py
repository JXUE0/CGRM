import asyncio
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from cgrm.engine import CGRMEngine
from cgrm.mcp_server import create_server
from cgrm.model import CGRMCompleteModel
from cgrm.schema import AssertCmd, CGRMError, validate_command


def _call_tool_text(server, name: str, arguments: dict) -> str:
    res = asyncio.run(server.call_tool(name, arguments))
    content = res.content if hasattr(res, "content") else res
    if isinstance(content, tuple):
        content = content[0]
    return content[0].text


def test_fix1_clear_does_not_delete_reasserted_baseline_axiom():
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(1)
    model.load_brain(
        {
            "dim": 16,
            "vault": {
                "oxígeno": F.normalize(torch.randn(16, generator=gen), dim=0),
                "corrosión": F.normalize(torch.randn(16, generator=gen), dim=0),
            },
            "rotors": {},
            "axioms_index": {"oxígeno": [("Causes", "corrosión")]},
        }
    )
    res = model.assert_relation_64("oxigeno", "Causes", "corrosión", w=1.0)
    assert res["ok"] is True
    model.clear_dynamic_memory()
    assert ("Causes", "corrosión") in model.axioms_index.get("oxígeno", [])


def test_fix2_rotor_add_overflow_returns_err_domain_not_traceback():
    model = CGRMCompleteModel(dim=16)
    eng = CGRMEngine(model)
    res = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "bin",
                    "op": "add",
                    "a": {"t": "num", "v": 1e308},
                    "b": {"t": "num", "v": 1e308},
                },
            }
        )
    )
    assert res["ok"] is False
    assert res["code"] == "ERR_DOMAIN"


def test_fix3_non_finite_geo_and_vector_return_err_domain():
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(2)
    model.load_brain(
        {
            "dim": 16,
            "vault": {
                "agua": F.normalize(torch.randn(16, generator=gen), dim=0),
                "fuego": F.normalize(torch.randn(16, generator=gen), dim=0),
            },
            "rotors": {},
            "axioms_index": {},
        }
    )
    eng = CGRMEngine(model)

    # Overflowing geo multivector
    r_geo = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "bin",
                    "op": "geo",
                    "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 1e200}, "b": {"t": "var", "name": "agua"}},
                    "b": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 1e200}, "b": {"t": "var", "name": "fuego"}},
                },
            }
        )
    )
    assert r_geo["ok"] is False
    assert r_geo["code"] == "ERR_DOMAIN"

    # Overflowing top-level vector
    r_vec = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "bin",
                    "op": "mul",
                    "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 1e200}, "b": {"t": "num", "v": 1e200}},
                    "b": {"t": "var", "name": "agua"},
                },
            }
        )
    )
    assert r_vec["ok"] is False
    assert r_vec["code"] == "ERR_DOMAIN"


def test_fix4_mcp_rejects_bool_and_schema_rejects_numeric_string_coercion():
    server, _ = create_server(weights_path=None)
    err = _call_tool_text(server, "cgrm_assert", {"s": "x", "r": "value", "o": True})
    assert err.startswith("ERR_SYNTAX:")

    res_str_num = validate_command(
        json.dumps({"op": "assert", "s": "x", "r": "value", "o": "9.81"}),
        known_entities=set(),
        known_relations=set(),
    )
    assert isinstance(res_str_num, CGRMError)
    assert res_str_num.code == "ERR_SYNTAX"


def test_fix5_correlated_subjects_do_not_false_contradict():
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(3)
    v_fuego = F.normalize(torch.randn(16, generator=gen), dim=0)
    # Create incendio highly correlated with fuego (cos ~ 0.85)
    noise = F.normalize(torch.randn(16, generator=gen), dim=0)
    v_incendio = F.normalize(0.85 * v_fuego + 0.52 * noise, dim=0)
    model.load_brain(
        {
            "dim": 16,
            "vault": {
                "fuego": v_fuego,
                "incendio": v_incendio,
                "vapor": F.normalize(torch.randn(16, generator=gen), dim=0),
                "ceniza": F.normalize(torch.randn(16, generator=gen), dim=0),
            },
            "rotors": {"Causes": torch.eye(16)},
            "axioms_index": {},
        }
    )
    r1 = model.assert_relation_64("fuego", "Causes", "vapor", w=1.0)
    r2 = model.assert_relation_64("incendio", "Causes", "ceniza", w=1.0)
    assert r1["ok"] is True
    assert r2["ok"] is True


def test_fix6_rejected_contradiction_does_not_leak_entity_into_vault():
    model = CGRMCompleteModel(dim=16)
    r1 = model.assert_relation_64("fuego", "Causes", "vapor", w=1.0)
    assert r1["ok"] is True
    r2 = model.assert_relation_64("fuego", "Causes", "fantasma_rechazado", w=1.0)
    assert r2["ok"] is False
    assert r2["code"] == "ERR_CONTRADICTION"
    assert "fantasma_rechazado" not in model.vault
    assert "fantasma_rechazado" not in model._session_vault_keys


def test_fix7_accent_and_nfc_normalization_for_non_vault_scalars():
    model = CGRMCompleteModel(dim=16)
    eng = CGRMEngine(model)
    r1 = eng.execute_json(json.dumps({"op": "assert", "s": "presión", "r": "value", "o": 101.3}))
    assert r1["ok"] is True
    r2 = eng.execute_json(json.dumps({"op": "assert", "s": "presion", "r": "value", "o": 102.5}))
    assert r2["ok"] is True
    assert len(model.scalar_store) == 1

    # Query without accent
    q = eng.execute_json(json.dumps({"op": "query", "s": "presion", "r": "?", "o": "?"}))
    assert q["ok"] is True
    assert any(math.isclose(m["o"], 102.5) for m in q["matches"])

    # NFD vs NFC
    eng.execute_json(json.dumps({"op": "assert", "s": "cafe\u0301_test", "r": "value", "o": 1.0}))
    eng.execute_json(json.dumps({"op": "assert", "s": "café_test", "r": "value", "o": 2.0}))
    cafe_keys = [k for k in model.scalar_store if "caf" in k]
    assert len(cafe_keys) == 1


def test_fix8_prefer_vector_propagates_through_neg_inside_dot():
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(4)
    model.load_brain(
        {
            "dim": 16,
            "vault": {
                "velocidad": F.normalize(torch.randn(16, generator=gen), dim=0),
                "agua": F.normalize(torch.randn(16, generator=gen), dim=0),
            },
            "rotors": {},
            "axioms_index": {},
        }
    )
    eng = CGRMEngine(model)
    eng.execute_json(json.dumps({"op": "assert", "s": "velocidad", "r": "value", "o": 9.81}))

    r = eng.execute_json(
        json.dumps(
            {
                "op": "eval",
                "expr": {
                    "t": "bin",
                    "op": "dot",
                    "a": {"t": "un", "op": "neg", "a": {"t": "var", "name": "velocidad"}},
                    "b": {"t": "var", "name": "velocidad"},
                },
            }
        )
    )
    assert r["ok"] is True
    assert math.isclose(r["value"], -1.0, rel_tol=1e-6)


def test_fix9_mcp_uses_weights_only_true():
    src = (Path(__file__).resolve().parent.parent / "src" / "cgrm" / "mcp_server.py").read_text(encoding="utf-8")
    assert "weights_only=True" in src
    assert "weights_only=False" not in src


def test_fix10_gbnf_matches_schema_lexical_rules():
    text = (Path(__file__).resolve().parent.parent / "src" / "cgrm" / "cgrm.gbnf").read_text(encoding="utf-8")
    assert "ident-lead ::= [a-zA-Z\\xC0-\\xD6\\xD8-\\xF6\\xF8-\\xFF" in text
    assert "\\r" in text
