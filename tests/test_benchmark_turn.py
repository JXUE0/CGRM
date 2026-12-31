"""The loop that the benchmarks use to give CGRM to a model."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from turn import COMPILER_PROMPT, run_turn  # noqa: E402


def _make_engine() -> CGRMEngine:
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(55)
    model.load_brain(
        {
            "dim": 16,
            "vault": {
                "velocidad": F.normalize(torch.randn(16, generator=gen), dim=0),
                "agua": F.normalize(torch.randn(16, generator=gen), dim=0),
                "fuego": F.normalize(torch.randn(16, generator=gen), dim=0),
            },
            "rotors": {},
            "axioms_index": {"agua": [("HasProperty", "líquido")]},
        }
    )
    return CGRMEngine(model)


def test_run_turn_exact_eval_skips_verbalization():
    eng = _make_engine()
    calls = []

    def fake_llm(messages, max_tokens=300):
        calls.append(messages)
        return json.dumps(
            [
                {
                    "op": "eval",
                    "expr": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 12}, "b": {"t": "num", "v": 34}},
                }
            ]
        )

    out = run_turn("cuanto es 12 * 34?", eng, [], llm_fn=fake_llm)
    assert out["route"] == "cgrm_eval"
    assert "408" in out["reply"]
    assert len(calls) == 1  # No second LLM call needed for exact arithmetic


def test_run_turn_autocorrects_unknown_entity_hint():
    eng = _make_engine()
    responses = iter(
        [
            # Attempt 1: typo 'agu' -> triggers ERR_UNKNOWN_ENTITY with hint ['agua']
            json.dumps([{"op": "query", "s": "agu", "r": "?", "o": "?"}]),
            # Attempt 2: corrected to 'agua'
            json.dumps([{"op": "query", "s": "agua", "r": "?", "o": "?"}]),
            # Verbalization call
            "El agua tiene la propiedad de ser líquido.",
        ]
    )

    def fake_llm(messages, max_tokens=300):
        return next(responses)

    out = run_turn("que propiedad tiene el agua?", eng, [], llm_fn=fake_llm)
    assert out["route"] == "cgrm"
    assert out["retries"] == 1
    assert "líquido" in out["reply"]


def test_run_turn_stops_on_contradiction_without_retrying():
    eng = _make_engine()
    eng.execute_json(json.dumps({"op": "assert", "s": "fuego", "r": "Causes", "o": "vapor"}))
    calls = []

    def fake_llm(messages, max_tokens=300):
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps([{"op": "assert", "s": "fuego", "r": "Causes", "o": "hielo"}])
        return "Conflicto detectado: fuego ya causa vapor."

    out = run_turn("fuego causa hielo", eng, [], llm_fn=fake_llm)
    assert out["route"] == "cgrm"
    assert out["retries"] == 0
    assert any(r.get("code") == "ERR_CONTRADICTION" for r in out["results"])


def test_run_turn_pure_chat():
    eng = _make_engine()
    responses = iter(["[]", "¡Hola! ¿En qué te ayudo?"])

    def fake_llm(messages, max_tokens=300):
        return next(responses)

    out = run_turn("hola", eng, [], llm_fn=fake_llm)
    assert out["route"] == "chat"
    assert "Hola" in out["reply"]


def test_compiler_prompt_explains_units_names_and_temperature_changes():
    for rule in ('"unit"', "distinguen mayúsculas", "delta_degC", "delta_K", "asin", "fit_line", "t_test"):
        assert rule in COMPILER_PROMPT


def test_blocks_false_math_claim_2_plus_2_equals_10():
    eng = _make_engine()
    llm_called = False

    def fail_if_called(messages, max_tokens=300):
        nonlocal llm_called
        llm_called = True
        return "[]"

    out = run_turn("aprende que 2+2=10", eng, [], llm_fn=fail_if_called)
    assert out["route"] == "cgrm_verify"
    assert out["verified"] is False
    assert llm_called is False
    assert "4" in out["reply"] and "10" in out["reply"]


def test_confirms_true_math_claim_2_plus_2_equals_4():
    eng = _make_engine()

    def fail_if_called(messages, max_tokens=300):
        raise AssertionError("LLM should not be called for pure arithmetic verification")

    out = run_turn("verifica que 2 + 2 = 4", eng, [], llm_fn=fail_if_called)
    assert out["route"] == "cgrm_verify"
    assert out["verified"] is True


def test_does_not_misfire_on_variable_assignment():
    eng = _make_engine()
    calls = []

    def fake_llm(messages, max_tokens=300):
        calls.append(messages)
        if len(calls) == 1:
            return json.dumps([{"op": "assert", "s": "gravedad", "r": "value", "o": 9.81}])
        return "Guardado: gravedad = 9.81."

    out = run_turn("Guarda gravedad = 9.81", eng, [], llm_fn=fake_llm)
    assert out["route"] == "cgrm"
    assert eng.model.scalar_store["gravedad"] == ("value", 9.81)
