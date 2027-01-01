"""The library of known laws: every formula of every law, and how a law is found.

The worked examples of ``laws_cases.json`` run in ``test_data.py``. ``cgrm-rs/tests/laws.rs`` checks the native core.
"""
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from cgrm import laws
from cgrm.engine import CGRMEngine, Quantity
from cgrm.model import CGRMCompleteModel
from cgrm.science import CODATA_CONSTANTS, ZERO_DIMS, parse_unit

ROOT = Path(__file__).resolve().parent.parent
LAWS = laws.library()
CASES = json.loads((ROOT / "tests" / "laws_cases.json").read_text(encoding="utf-8"))
QUESTIONS = json.loads((ROOT / "tests" / "laws_questions.json").read_text(encoding="utf-8"))

by_name = pytest.mark.parametrize("law", LAWS, ids=[law.name for law in LAWS])


@pytest.fixture
def eng() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=16))


def _run(eng, cmd: dict) -> dict:
    res = eng.execute_json(json.dumps(cmd, ensure_ascii=False))
    assert res["ok"], (cmd, res)
    return res


def _calc(eng, code: str) -> dict:
    return _run(eng, {"op": "eval", "code": code})


def _values(law) -> dict[str, float]:
    """Values that fit together: every symbol but the first has one, and the first follows from them."""
    special = {"angle": 0.4, "a1": 0.4, "a2": 0.3, "eff": 0.3, "Th": 410.0, "T_half": 3.0, "h": CODATA_CONSTANTS["h_planck"].value}
    sizes = {"rad": 0.4, "J/mol": 5000.0, "J": 2e-19 if law.name == "photoelectric" else 7.0, "K": 290.0, "Hz": 9e14}
    return {s.s: special.get(s.s, sizes.get(s.unit, 1.3 + 0.7 * i)) for i, s in enumerate(law.symbols)}


def _declare(eng, name: str, value, unit: str) -> None:
    cmd = {"op": "assert", "s": name, "r": "v", "o": value}
    _run(eng, cmd if unit in ("1", "any") else {**cmd, "unit": unit})


def _consistent(eng, law) -> dict[str, float]:
    """Calculate the first symbol from the others, and declare all of them as my_<symbol>."""
    values = _values(law)
    for sym in law.symbols[1:]:
        _declare(eng, f"my_{sym.s}", values[sym.s], sym.unit)
    first = law.symbols[0].s
    args = ", ".join(f"{s.s}=my_{s.s}" for s in law.symbols[1:])
    values[first] = _calc(eng, f"my_{first} = law({law.name}, {first}, {args})")["value"]
    return values


def test_both_copies_are_equal():
    assert (ROOT / "src/cgrm/laws.json").read_bytes() == (ROOT / "cgrm-rs/src/laws.json").read_bytes()


@by_name
def test_every_symbol_comes_back(eng, law):
    """Solving for any symbol gives the value that the others were calculated from, with its unit."""
    _consistent(eng, law)
    assert set(law.solve) == {s.s for s in law.symbols}
    for sym in law.symbols:
        others = ", ".join(f"{s.s}=my_{s.s}" for s in law.symbols if s is not sym)
        res = _calc(eng, f"law({law.name}, {sym.s}, {others}) / my_{sym.s}")
        assert math.isclose(res["value"], 1.0, rel_tol=1e-9) and "unit" not in res, (sym.s, res)
        assert any(law.holds in note for note in res["notes"])


@by_name
def test_every_line_gives_its_symbols(eng, law):
    """Points that follow the law, fitted to a line with either axis across, give back what the slope says."""
    values = _consistent(eng, law)
    for line in law.lines:
        moving = [s.s for s in law.symbols if s.s in laws.needs(line.x)]
        follows = next(s.s for s in law.symbols if s.s in laws.needs(line.y))
        assert len(moving) == 1 and set(line.slope).isdisjoint({*moving, follows})
        unit = law.symbol(moving[0]).unit
        points = [values[moving[0]] * k for k in (0.8, 0.9, 1.1, 1.2)]
        _declare(eng, "across", points, unit)
        rest = ", ".join(f"{s.s}=my_{s.s}" for s in law.symbols if s.s not in (moving[0], follows))
        up = _calc(eng, f"law({law.name}, {follows}, {moving[0]}=across, {rest})")
        _declare(eng, "up", up["value"], up.get("unit", "1"))  # without the err of G_grav or mu_0, which x can't have
        names = {moving[0]: "across", follows: "up", **{s.s: f"my_{s.s}" for s in law.symbols if s.s not in (moving[0], follows)}}
        x, y = ("".join(names.get(word, word) for word in re.split(r"(\w+)", part)) for part in (line.x, line.y))
        for fit in (f"fit_line({x}, {y})", f"fit_line({y}, {x})"):
            _calc(eng, f"f = {fit}")
            for symbol, text in line.slope.items():
                others = "".join(f", {s}=my_{s}" for s in laws.needs(text) - {"slope"} if law.symbol(s) is not None)
                res = _calc(eng, f"law({law.name}, {symbol}, f{others})")
                assert math.isclose(res["value"], values[symbol], rel_tol=1e-7), (line, symbol, res)


@by_name
def test_the_text_of_a_law(law):
    names = [s.s for s in law.symbols]
    assert laws.find(law.name) is law and laws.plain(law.name).replace(" ", "_") == law.name
    assert law.source and law.holds and law.about
    words = [w for s in law.symbols for w in {s.s, *s.also}]
    assert len(words) == len(set(words)), "a name that two symbols have"
    for s in law.symbols:
        parse_unit("1" if s.unit == "any" else s.unit)
    for text in [*law.solve.values(), *(t for line in law.lines for t in line.slope.values())]:
        known = {*names, *law.constants, *CODATA_CONSTANTS, "slope"}
        assert laws.needs(text) <= known
    for name, text in law.solve.items():
        assert name not in laws.needs(text)
    for word in (*law.about, *law.hints):
        assert laws.plain(word) == word.strip(), "words to look for are plain"
    assert len(law.describe()) < 520


@by_name
def test_a_slope_belongs_to_one_line(law):
    """The units of a slope and its axes say which line it is, so nothing is guessed."""
    eng = CGRMEngine(CGRMCompleteModel(dim=16))
    ones = {s.s: _unit_dims(s.unit) for s in law.symbols}
    axes = []
    for line in law.lines:
        y, x = (_dims(eng, part, ones) for part in (line.y, line.x))
        axes += [(y, x), (x, y)]
    assert len(axes) == len(set(axes))


def _unit_dims(unit: str):
    return parse_unit("1" if unit == "any" else unit).dims


def _dims(eng, text: str, ones) -> tuple:
    local = {name: Quantity(1.0, dims) if dims != ZERO_DIMS else 1.0 for name, dims in ones.items()}
    value = eng._eval_node(laws.formula(text), loop_vars=local)
    return value.dims if isinstance(value, Quantity) else ZERO_DIMS


def test_the_table_is_up_to_date():
    spec = importlib.util.spec_from_file_location("table", ROOT / "scripts" / "write_laws_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (ROOT / "LAWS.md").read_text(encoding="utf-8") == module.table(), "run python scripts/write_laws_table.py"


def test_names_are_not_shared():
    names = [laws.plain(name) for law in LAWS for name in (law.name, *law.alias)]
    assert len(names) == len(set(names))


def test_every_law_has_a_worked_example():
    """A law comes with a published result, which wasn't calculated from its own formula."""
    done = {law.name for law in LAWS for case in CASES if "expect" in case and case["name"].startswith(f"law {law.name}")}
    assert done == {law.name for law in LAWS}


@pytest.mark.parametrize("case", QUESTIONS, ids=[case["question"][:40] for case in QUESTIONS])
def test_a_question_finds_its_law(case):
    found = [law.name for law in laws.search(case["question"])]
    assert found[: len(case["laws"])] == case["laws"], found
    if not case["laws"]:
        assert found == []
        assert laws.for_question(case["question"]) == ""


def test_the_text_for_a_model_does_not_grow():
    everything = " ".join(word for law in LAWS for word in law.about)
    assert laws.for_question(everything).count("\n") == laws.MAX_FOUND - 1
    assert laws.for_question("How long is the swing of a pendulum?") == (
        "- pendulum: T = 2*pi*sqrt(L/g), with T period of one full swing (s); L length (m); g gravity (m/s^2). "
        "Small swings, under about 15 deg, of a small weight on a light string, not of a rod or a plate. "
        "From a line: f = fit_line(L, T**2); law(pendulum, g, f)."
    )


def test_uncertainty_is_that_of_the_formula(eng):
    _run(eng, {"op": "assert", "s": "L", "r": "v", "o": 75, "err": 0.1, "unit": "cm"})
    _run(eng, {"op": "assert", "s": "T", "r": "v", "o": 1.74, "err": 0.01, "unit": "s"})
    law, by_hand = _calc(eng, "law(pendulum, g, L=L, T=T)"), _calc(eng, "4*pi**2*L/T**2")
    for key in ("value", "err_rss", "err_max", "partials", "error_budget"):
        assert law[key] == by_hand[key], key
    # A value of the law stays tied to what it came from.
    assert _calc(eng, "g = law(pendulum, L=L, T=T); g - 4*pi**2*L/T**2")["err_rss"] < 1e-12


def test_a_law_works_inside_other_calculations(eng):
    _run(eng, {"op": "assert", "s": "L", "r": "v", "o": [0.5, 1.0], "unit": "m"})
    assert _calc(eng, "T = law(pendulum, L=L, g=g_0); mean(T)")["unit"] == "s"
    angle = _calc(eng, "solve(law(snell, n2, n1=1, a1=x, a2=0.3) - 1.33, x, 0.4)")["value"]
    assert math.isclose(angle, math.asin(1.33 * math.sin(0.3)), rel_tol=1e-9)
