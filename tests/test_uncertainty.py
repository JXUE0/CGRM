"""The err of results that bend within the err of their inputs, where the first derivatives are not enough.

``uncertainty_cases.json`` holds the cases. ``cgrm-rs/tests/uncertainty.rs`` runs the same file against the native core.
Expected values come from the source each case names, not from CGRM.
"""
import json
import math
from pathlib import Path

import pytest

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

CASES = json.loads((Path(__file__).parent / "uncertainty_cases.json").read_text(encoding="utf-8"))


@pytest.fixture
def eng() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=16))


def _run(eng: CGRMEngine, cmd: dict) -> dict:
    return eng.execute_json(json.dumps(cmd))


def _let(eng: CGRMEngine, name: str, value, err) -> None:
    assert _run(eng, {"op": "assert", "s": name, "r": "value", "o": value, "err": err})["ok"]


def _calc(eng: CGRMEngine, code: str, **extra) -> dict:
    return _run(eng, {"op": "eval", "code": code, **extra})


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_case(eng, case):
    for cmd in case["setup"]:
        assert _run(eng, cmd)["ok"]
    res = _calc(eng, case["code"])
    if "error" in case:
        assert res.get("code") == case["error"] and case["contains"] in res["error"], res
        return
    assert res["ok"], res
    if "err_rss" in case:
        assert math.isclose(res["err_rss"], case["err_rss"], rel_tol=case["rel"], abs_tol=1e-15), res
        assert ("nonlinear" in res) != case.get("exact", False), res
    if "mean" in case:
        assert abs(res["nonlinear"]["mean"] - case["mean"]) <= 0.02 * case["err_rss"], res
        low, high = res["nonlinear"]["interval_95"]
        assert low < case["mean"] < high, res
    for text in case.get("notes", []):
        assert any(text in note for note in res["notes"]), res


def test_a_stored_result_keeps_how_it_bends(eng):
    """The same formula in one step or in several, or through a variable bound by an earlier command."""
    _let(eng, "x", 0.2, 0.5)
    whole = _calc(eng, "exp(x**2) - x")
    steps = _calc(eng, "y = x**2; exp(y) - x")
    assert _calc(eng, "x**2", bind="z")["ok"]
    later = _calc(eng, "exp(z) - x")
    assert whole["err_rss"] == steps["err_rss"] == later["err_rss"]
    assert steps["bound_vars"]["y"]["nonlinear"] == _calc(eng, "x**2")["nonlinear"]


def test_a_new_declaration_does_not_change_what_was_computed_before(eng):
    _let(eng, "x", 0.0, 0.5)
    before = _calc(eng, "x**2", bind="y")
    _let(eng, "x", 3.0, 0.1)
    assert _calc(eng, "y")["err_rss"] == before["err_rss"]
    independent = _calc(eng, "y + x")
    assert math.isclose(independent["err_rss"], math.hypot(before["err_rss"], 0.1), rel_tol=0.01), independent


def test_the_budget_tells_what_each_input_adds(eng):
    _let(eng, "a", 0.0, 0.5)
    _let(eng, "b", 1.0, 0.1)
    res = _calc(eng, "a**2 + b")
    assert math.isclose(res["error_budget"]["a"], math.sqrt(2) / 4, rel_tol=0.01), res
    assert math.isclose(res["error_budget"]["b"], 0.1, rel_tol=0.01), res
    assert math.isclose(res["err_max"], 0.35, rel_tol=1e-9), res


def test_every_value_of_a_list_has_its_own_err(eng):
    _let(eng, "d", [0.0, 1.0, 100.0], 0.5)
    res = _calc(eng, "d**2")
    expected = [math.sqrt(4 * v * v * 0.25 + 2 * 0.0625) for v in (0.0, 1.0, 100.0)]
    assert all(math.isclose(g, w, rel_tol=0.01) for g, w in zip(res["err_rss"], expected)), res
    assert "value 0 of the list" in _calc(eng, "sqrt(d + 0.001)")["error"]


def test_a_formula_too_long_to_repeat_says_so(eng):
    _let(eng, "x", 1.0, 0.1)
    _let(eng, "acc", 0.0, 0.0)
    res = _calc(eng, "acc = 0.5*sin(acc + x) + 1e-9*(" + " + ".join(["cos(acc*x)"] * 100) + ")", repeat=1000)
    assert res["ok"] and any("too long" in note for note in res["notes"]), res
    assert "nonlinear" not in res


def test_the_same_question_gives_the_same_answer(eng):
    _let(eng, "x", 1.0, 0.4)
    first, second = _calc(eng, "exp(sin(x)**2)"), _calc(eng, "exp(sin(x)**2)")
    assert {**first, "latency_ms": 0} == {**second, "latency_ms": 0}


def test_a_fit_weighs_with_the_err_of_a_formula_that_bends(eng):
    """The usual fits of a decay and of an inverse, with the err of ordinary readings."""
    _let(eng, "t", [1, 2, 3, 4], 0)
    _let(eng, "N", [100, 60, 37, 22], [5, 5, 3, 2])
    errs = _calc(eng, "log(N)")["err_rss"]
    _let(eng, "y", [math.log(n) for n in (100, 60, 37, 22)], errs)
    bent, plain = _calc(eng, "fit_line(t, log(N))"), _calc(eng, "fit_line(t, y)")
    for name in ("slope", "intercept"):
        assert math.isclose(bent[name]["value"], plain[name]["value"], rel_tol=1e-12)
        assert math.isclose(bent[name]["err_rss"], plain[name]["err_rss"], rel_tol=0.01)
    assert "bends" in str(bent["notes"])


def test_a_fit_refuses_a_point_without_useful_err(eng):
    _let(eng, "t", [1, 2, 3, 4], 0)
    _let(eng, "N", [100, 60, 37, 0.5], [5, 5, 3, 2])
    res = _calc(eng, "f = fit_line(t, log(N))")
    assert res["code"] == "ERR_DOMAIN" and "value 3 of y has no useful err" in res["error"], res
