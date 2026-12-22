import json

import torch
import torch.nn.functional as F

from cgrm import hybrid as cgrm_hybrid
from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def _make_base_model() -> CGRMCompleteModel:
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(77)
    vault = {
        w: F.normalize(torch.randn(16, generator=gen), dim=0)
        for w in ("agua", "líquido", "sólido", "calor", "frío")
    }
    axioms = {
        "agua": [("HasProperty", "líquido")],
        "líquido": [("Antonym", "sólido")],
        "sólido": [("Antonym", "líquido")],
        "calor": [("Antonym", "frío")],
        "frío": [("Antonym", "calor")],
    }
    model.load_brain({"dim": 16, "vault": vault, "rotors": {}, "axioms_index": axioms})
    return model


def test_base_antonym_conflict_blocks_water_is_solid():
    model = _make_base_model()
    res = model.assert_relation_64("agua", "HasProperty", "sólido", w=1.0)
    assert res["ok"] is False
    assert res["code"] == "ERR_CONTRADICTION"
    assert "líquido" in res["message"]
    assert ("HasProperty", "sólido") not in model.axioms_index.get("agua", [])


def test_direct_antonym_conflict_blocks_positive_assertion():
    model = _make_base_model()
    res = model.assert_relation_64("calor", "SimilarTo", "frío", w=1.0)
    assert res["ok"] is False
    assert res["code"] == "ERR_CONTRADICTION"
    assert ("SimilarTo", "frío") not in model.axioms_index.get("calor", [])


def test_hybrid_blocks_false_math_claim_2_plus_2_equals_10():
    eng = CGRMEngine(_make_base_model())
    llm_called = False

    def fail_if_called(messages, max_tokens=300):
        nonlocal llm_called
        llm_called = True
        return "[]"

    out = cgrm_hybrid.run_turn("aprende que 2+2=10", eng, [], llm_fn=fail_if_called)
    assert out["route"] == "cgrm_verify"
    assert out["verified"] is False
    assert llm_called is False
    assert "4" in out["reply"] and "10" in out["reply"]


def test_hybrid_confirms_true_math_claim_2_plus_2_equals_4():
    eng = CGRMEngine(_make_base_model())

    def fail_if_called(messages, max_tokens=300):
        raise AssertionError("LLM should not be called for pure arithmetic verification")

    out = cgrm_hybrid.run_turn("verifica que 2 + 2 = 4", eng, [], llm_fn=fail_if_called)
    assert out["route"] == "cgrm_verify"
    assert out["verified"] is True


def test_hybrid_does_not_misfire_on_variable_assignment():
    eng = CGRMEngine(_make_base_model())
    calls = []

    def fake_llm(messages, max_tokens=300):
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps([{"op": "assert", "s": "gravedad", "r": "value", "o": 9.81}])
        return "Guardado: gravedad = 9.81."

    out = cgrm_hybrid.run_turn("Guarda gravedad = 9.81", eng, [], llm_fn=fake_llm)
    assert out["route"] == "cgrm"
    assert eng.model.scalar_store["gravedad"] == ("value", 9.81)
