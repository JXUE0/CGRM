"""Lists of data: arithmetic, statistics, fits and tests, and other faults that both engines had.

``data_cases.json``, ``engine_cases.json`` and ``laws_cases.json`` hold the cases. ``cgrm-rs/tests/data.rs`` runs the same files against the
native core.
Expected values come from the source each case names, not from CGRM.
"""
import json
import math
from pathlib import Path

import pytest

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

HERE = Path(__file__).parent
CASES = [
    case
    for name in ("data_cases.json", "engine_cases.json", "laws_cases.json")
    for case in json.loads((HERE / name).read_text(encoding="utf-8"))
]


@pytest.fixture
def eng() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=16))


def _run(eng: CGRMEngine, cmd: dict) -> dict:
    return eng.execute_json(json.dumps(cmd))


def _calc(eng: CGRMEngine, code: str, **extra) -> dict:
    return _run(eng, {"op": "eval", "code": code, **extra})


def _find(res, path: str):
    for key in path.split("."):
        if isinstance(res, list):
            res = res[int(key)]
        elif isinstance(res, dict) and key in res:
            res = res[key]
        else:
            return None
    return res


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_case(eng, case):
    for cmd in case["setup"]:
        res = _run(eng, cmd)
        assert res["ok"], res
    res = _run(eng, case.get("command") or {"op": "eval", "code": case["code"]})
    if "error" in case:
        assert res.get("code") == case["error"], res
        assert case.get("contains", "") in res["error"], res
        return
    assert res["ok"], res
    for path, want in case["expect"].items():
        got = _find(res, path)
        if isinstance(want, float):
            assert got is not None and math.isclose(got, want, rel_tol=case["rel"]), f"{path}: {got}, expected {want}"
        else:
            assert got == want, f"{path}: {got}, expected {want}"
    for path, limit in case.get("max", {}).items():
        assert abs(_find(res, path)) <= limit, f"{path}: {res}"
    for path in case.get("absent", []):
        assert _find(res, path) is None, f"{path}: {res}"
    for text in case.get("notes", []):
        assert any(text in note for note in res["notes"]), res


def test_declaring_a_list_reports_what_was_stored(eng):
    res = _run(eng, {"op": "assert", "s": "d", "r": "length", "o": [1, 2.5, 4], "err": 0.1, "unit": "cm"})
    assert res["ok"], res
    assert (res["kind"], res["n"], res["unit"], res["err"]) == ("list", 3, "m", 0.001)
    assert (res["min"], res["max"]) == (0.01, 0.04)
    listed = _run(eng, {"op": "state", "action": "list_entities"})["lists"]
    assert listed == {"d": {"r": "length", "n": 3}}
    found = _run(eng, {"op": "query", "s": "d", "r": "?", "o": "?"})["matches"]
    assert found[0]["o"] == "list of 3 values"
    assert _run(eng, {"op": "state", "action": "clear"})["ok"]
    assert _calc(eng, "mean(d)")["code"] == "ERR_DOMAIN"


@pytest.mark.parametrize(
    "extra, code",
    [
        ({"o": []}, "ERR_SYNTAX"),
        ({"o": [1.0] * 513}, "ERR_SYNTAX"),
        ({"o": [1, "a"]}, "ERR_SYNTAX"),
        ({"o": [1, True]}, "ERR_SYNTAX"),
        ({"o": [1, [2]]}, "ERR_SYNTAX"),
        ({"o": [1, 2], "err": -0.1}, "ERR_SYNTAX"),
        ({"o": [1, 2], "err": [0.1, -0.1]}, "ERR_SYNTAX"),
        ({"o": [1, 2], "err": [0.1]}, "ERR_DOMAIN"),
        ({"o": 1, "err": [0.1]}, "ERR_DOMAIN"),
        ({"o": [1, 2], "unit": "parsnip"}, "ERR_DIMENSION_MISMATCH"),
        ({"o": [1, -2], "unit": "K"}, "ERR_PHYSICAL_BOUND"),
    ],
)
def test_bad_lists_are_rejected(eng, extra, code):
    res = _run(eng, {"op": "assert", "s": "d", "r": "data", **extra})
    assert res.get("code") == code, res


def test_a_list_can_have_512_values(eng):
    assert _run(eng, {"op": "assert", "s": "d", "r": "data", "o": list(range(512)), "err": 0.5})["ok"]
    assert _calc(eng, "mean(d)")["value"] == 255.5


def test_the_loop_counter_reads_a_list(eng):
    assert _run(eng, {"op": "assert", "s": "x", "r": "data", "o": [1, 2, 4]})["ok"]
    assert _run(eng, {"op": "assert", "s": "acc", "r": "value", "o": 0})["ok"]
    assert _calc(eng, "acc = acc + x[i] * x[i]", repeat=3)["value"] == 21.0


def test_a_list_works_in_the_json_expression_format(eng):
    assert _run(eng, {"op": "assert", "s": "x", "r": "data", "o": [1, 2, 4]})["ok"]
    double = {"t": "bin", "op": "mul", "a": {"t": "num", "v": 2}, "b": {"t": "var", "name": "x"}}
    res = _run(eng, {"op": "eval", "expr": double, "bind": "y"})
    assert (res["kind"], res["value"], res["bound"]) == ("list", [2.0, 4.0, 8.0], "y")
    assert _calc(eng, "sum(y)")["value"] == 14.0


def test_standard_atomic_weights(eng):
    """Values of the Commission on Isotopic Abundances and Atomic Weights (ciaaw.org), read in December 2026."""
    for symbol, weight in json.loads((HERE / "atomic_weights.json").read_text(encoding="utf-8")).items():
        assert math.isclose(_calc(eng, f"molar_mass({symbol})")["value"], weight * 1e-3, rel_tol=1e-15), symbol
