"""Regression tests for the five findings recorded in eval/questions.md."""
import json
import math

import torch

import cgrm_hybrid
from cgrm_engine import CGRMEngine, scalars_equal
from cgrm_model import CGRMCompleteModel


def _num(v):
    return {"t": "num", "v": v}


def _bin(op, a, b):
    return {"t": "bin", "op": op, "a": a, "b": b}


def _var(name):
    return {"t": "var", "name": name}


def _eval(eng, expr):
    return eng.execute_json(json.dumps({"op": "eval", "expr": expr}))


def _engine():
    return CGRMEngine(CGRMCompleteModel(dim=128))


def _no_llm(messages, max_tokens=300):
    raise AssertionError("LLM should not be called")


# Finding 1: add/sub must be IEEE-754 exact (eval case B3)
def test_add_sub_match_ieee754():
    eng = _engine()
    for a, b in ((1.0, 2.0), (999999.0, 1.0), (0.1, 0.2), (525232.0, 936416.0), (5400.0, 89.0)):
        assert _eval(eng, _bin("add", _num(a), _num(b)))["value"] == a + b
        assert _eval(eng, _bin("sub", _num(a), _num(b)))["value"] == a - b


# Finding 2: eq and the claim verifier must catch large off-by-one errors (B4, C2)
def test_eq_catches_off_by_one_at_large_magnitude():
    eng = _engine()
    assert _eval(eng, _bin("eq", _num(10000000000), _num(10000000001)))["value"] is False
    assert _eval(eng, _bin("eq", _bin("add", _num(0.1), _num(0.2)), _num(0.3)))["value"] is True
    assert scalars_equal(1e10, 1e10) and not scalars_equal(1e10, 1e10 + 1)


def test_hybrid_rejects_ten_digit_off_by_one_claim():
    out = cgrm_hybrid.run_turn("Aprende que 99999 * 100001 = 9999999998.", _engine(), [], llm_fn=_no_llm)
    assert out["route"] == "cgrm_verify"
    assert out["verified"] is False
    assert "9,999,999,999" in out["reply"]


def test_hybrid_does_not_confirm_claims_beyond_2_pow_53():
    out = cgrm_hybrid.run_turn("Aprende que 123456789 * 987654321 = 121932631112635268", _engine(), [], llm_fn=_no_llm)
    assert out["route"] == "cgrm_verify"
    assert out["verified"] is None
    assert "2^53" in out["reply"]


# Finding 3: a claim inside a larger request must not hijack it (C3)
def test_embedded_claim_goes_through_compiler():
    calls = []

    def fake_llm(messages, max_tokens=300):
        calls.append(messages)
        return json.dumps([{"op": "eval", "expr": _bin("mul", _num(5), _num(6))}])

    out = cgrm_hybrid.run_turn("Si 2 + 2 = 4, calcula 5 * 6.", _engine(), [], llm_fn=fake_llm)
    assert calls, "compiler should be called"
    assert out["route"] == "cgrm_eval"
    assert out["reply"].endswith("30")


def test_bare_claims_still_use_shortcut():
    for q in ("aprende que 2+2=10", "verifica que 2 + 2 = 4", "Aprende que (847 * 629) - 118 = 532644"):
        out = cgrm_hybrid.run_turn(q, _engine(), [], llm_fn=_no_llm)
        assert out["route"] == "cgrm_verify"


# Finding 4: geo's bivector must match wedge and give the true angle (G2)
def test_geo_bivector_matches_wedge_and_true_angle():
    model = CGRMCompleteModel(dim=128)
    model.vault["uno"] = torch.tensor([1.0] + [0.0] * 127)
    model.vault["dos"] = torch.tensor([0.5, math.sqrt(3) / 2] + [0.0] * 126)
    model._invalidate_cache()
    eng = CGRMEngine(model)
    wedge = _eval(eng, _bin("wedge", _var("uno"), _var("dos")))["value"]
    geo = _eval(eng, _bin("geo", _var("uno"), _var("dos")))["value"]
    assert math.isclose(geo["bivector_norm"], wedge, rel_tol=1e-6)
    assert math.isclose(geo["angle_deg"], 60.0, abs_tol=1e-4)


# Finding 5: direct answers keep rounding requests and do not call >2^53 values exact (A2, B1)
def _direct_eval_llm(expr):
    def fake_llm(messages, max_tokens=300):
        return json.dumps([{"op": "eval", "expr": expr}])

    return fake_llm


def test_direct_eval_honors_requested_decimals():
    out = cgrm_hybrid.run_turn(
        "¿Cuánto es 17 dividido entre 3? Redondea a 4 decimales.",
        _engine(),
        [],
        llm_fn=_direct_eval_llm(_bin("div", _num(17), _num(3))),
    )
    assert out["reply"].endswith("5.6667")


def test_direct_eval_flags_values_beyond_2_pow_53():
    out = cgrm_hybrid.run_turn(
        "Calcula exactamente 2^53 + 1.",
        _engine(),
        [],
        llm_fn=_direct_eval_llm(_bin("add", _bin("pow", _num(2), _num(53)), _num(1))),
    )
    label = out["reply"].split(":")[0]
    assert "aproximado" in label and "exacto" not in label
    assert "2^53" in label
