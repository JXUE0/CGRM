"""Inverse trigonometric, hyperbolic, gamma and error functions.

The same cases run against the native core in ``cgrm-rs/tests/functions.rs``.
"""
import json
import math

import pytest

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

# Function, argument, value and derivative, computed with mpmath at 50 digits.
REFERENCE = [
    ("asin", 1e-09, 1e-09, 1.0),
    ("asin", 0.5, 0.5235987755982989, 1.1547005383792515),
    ("asin", 0.9999999, 1.5703491131957876, 2236.068033989975),
    ("asin", -1.0, -1.5707963267948966, None),
    ("acos", 1e-09, 1.5707963257948967, -1.0),
    ("acos", 0.5, 1.0471975511965979, -1.1547005383792515),
    ("acos", 0.9999999, 0.00044721359910904126, -2236.068033989975),
    ("acos", -1.0, 3.141592653589793, None),
    ("atan", 1e-09, 1e-09, 1.0),
    ("atan", 1.0, 0.7853981633974483, 0.5),
    ("atan", 10000000000.0, 1.5707963266948965, None),
    ("atan", -3.0, -1.2490457723982544, 0.1),
    ("sinh", 1e-09, 1e-09, 1.0),
    ("sinh", 1.0, 1.1752011936438014, 1.5430806348152437),
    ("sinh", -20.0, -242582597.70489514, 242582597.70489514),
    ("sinh", 700.0, 5.0711602736750225e+303, None),
    ("cosh", 1e-09, 1.0, 1e-09),
    ("cosh", 1.0, 1.5430806348152437, 1.1752011936438014),
    ("cosh", -20.0, 242582597.70489514, -242582597.70489514),
    ("cosh", 700.0, 5.0711602736750225e+303, None),
    ("tanh", 1e-09, 1e-09, 1.0),
    ("tanh", 0.5, 0.46211715726000974, 0.7864477329659274),
    ("tanh", -3.0, -0.9950547536867305, 0.00986603716544019),
    ("tanh", 30.0, 1.0, 3.502604305078608e-26),
    ("asinh", 1e-09, 1e-09, 1.0),
    ("asinh", 1.0, 0.881373587019543, 0.7071067811865476),
    ("asinh", -10000000000.0, -23.7189981105004, None),
    ("asinh", 1e+300, 691.4686750787737, None),
    ("acosh", 1.0, 0.0, None),
    ("acosh", 1.0000001, 0.0004472135919037347, 2236.067920945309),
    ("acosh", 2.0, 1.3169578969248168, 0.5773502691896257),
    ("acosh", 1e+300, 691.4686750787737, None),
    ("atanh", 1e-09, 1e-09, 1.0),
    ("atanh", 0.5, 0.5493061443340549, 1.3333333333333333),
    ("atanh", -0.9999999, -8.40562139102231, 5000000.252631792),
    ("gamma", 1e-09, 999999999.4227843, -9.999999999999999e+17),
    ("gamma", 0.5, 1.772453850905516, -3.480230906913262),
    ("gamma", 1.0000001, 0.9999999422784434, -0.5772154670903609),
    ("gamma", 5.0, 24.0, 36.146824042363214),
    ("gamma", 23.5, 5.361303587544414e+21, 1.6810758531919313e+22),
    ("gamma", 100.5, 9.320963104082716e+156, None),
    ("gamma", 171.5, 9.4833675668248e+307, None),
    ("gamma", -0.5, -3.544907701811032, -0.12935358979554004),
    ("gamma", -2.0000001, -4999999.546790821, -50000000163656.95),
    ("gamma", -30.25, -7.120020598361713e-33, -4.6760925421120596e-32),
    ("erf", 1e-09, 1.1283791670955127e-09, 1.1283791670955126),
    ("erf", 0.1, 0.1124629160182849, 1.1171516067889369),
    ("erf", 0.5, 0.5204998778130465, 0.8787825789354448),
    ("erf", 1.0, 0.8427007929497149, 0.4151074974205947),
    ("erf", 2.0, 0.9953222650189527, 0.020666985354092053),
    ("erf", -3.0, -0.9999779095030014, 0.00013925305194674786),
    ("erf", 6.0, 1.0, 2.617301239249265e-16),
    ("erfc", 1e-09, 0.9999999988716208, -1.1283791670955126),
    ("erfc", 0.5, 0.4795001221869535, -0.8787825789354448),
    ("erfc", 1.0, 0.15729920705028513, -0.4151074974205947),
    ("erfc", 2.0, 0.004677734981047266, -0.020666985354092053),
    ("erfc", 3.0, 2.209049699858544e-05, -0.00013925305194674786),
    ("erfc", 5.0, 1.537459794428035e-12, -1.5670866531017336e-11),
    ("erfc", 10.0, 2.088487583762545e-45, -4.197656231354417e-44),
    ("erfc", 26.0, 5.663192408856143e-296, -2.9470349932662697e-294),
    ("erfc", -1.0, 1.8427007929497148, -0.4151074974205947),
]


@pytest.fixture
def eng() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=16))


def _run(eng: CGRMEngine, cmd: dict) -> dict:
    return eng.execute_json(json.dumps(cmd))


def _let(eng: CGRMEngine, name: str, value: float, **extra) -> dict:
    res = _run(eng, {"op": "assert", "s": name, "r": "value", "o": value, **extra})
    assert res["ok"], res
    return res


def _calc(eng: CGRMEngine, code: str, **extra) -> dict:
    return _run(eng, {"op": "eval", "code": code, **extra})


@pytest.mark.parametrize("name, x, value, slope", REFERENCE)
def test_functions_match_the_reference(eng, name, x, value, slope):
    res = _calc(eng, f"{name}({x!r})")
    assert res["ok"], res
    assert math.isclose(res["value"], value, rel_tol=1e-14), res
    node = {"t": "un", "op": name, "a": {"t": "num", "v": x}}
    assert _run(eng, {"op": "eval", "expr": node})["value"] == res["value"]
    if slope is not None:
        _let(eng, "x", x, err=1e-12)
        res = _calc(eng, f"{name}(x)")
        assert math.isclose(res["value"], value, rel_tol=1e-14), res
        assert math.isclose(res["partials"]["x"], slope, rel_tol=1e-12), res


@pytest.mark.parametrize(
    "code",
    [
        "asin(1.0000001)", "acos(-2)", "acosh(0.5)", "atanh(1)", "atanh(-1)", "atan2(0, 0)",
        "gamma(0)", "gamma(-3)", "gamma(172)", "sinh(800)", "cosh(-800)",
    ],
)
def test_outside_the_domain_is_an_error(eng, code):
    res = _calc(eng, code)
    assert not res["ok"], res
    assert res["code"] == "ERR_DOMAIN", res


@pytest.mark.parametrize("name, x", [("asin", 1.0), ("acos", -1.0), ("acosh", 1.0)])
def test_uncertainty_where_the_derivative_is_infinite_is_an_error(eng, name, x):
    _let(eng, "x", x, err=0.01)
    res = _calc(eng, f"{name}(x)")
    assert res.get("code") == "ERR_DOMAIN", res


def test_functions_need_a_number_without_unit(eng):
    _let(eng, "L", 0.5, unit="m")
    for name in {row[0] for row in REFERENCE}:
        assert _calc(eng, f"{name}(L)").get("code") == "ERR_DIMENSION_MISMATCH", name


def test_refraction_angle_with_uncertainty(eng):
    """Snell's law: sin(t2) = n1 sin(t1) / n2."""
    _let(eng, "theta", 30.0, unit="deg", err=0.5)
    res = _calc(eng, "asin(1.000293 * sin(theta) / 1.333)")
    ratio = 1.000293 * math.sin(math.radians(30.0)) / 1.333
    slope = 1.000293 / 1.333 * math.cos(math.radians(30.0)) / math.sqrt(1.0 - ratio**2)
    assert math.isclose(res["value"], math.asin(ratio), rel_tol=1e-14)
    assert math.isclose(res["err_rss"], slope * math.radians(0.5), rel_tol=1e-12)
    assert res["unit"] == "rad"


def test_inverse_angles_say_they_are_in_radians(eng):
    assert _calc(eng, "a = atan(1)")["unit"] == "rad"
    assert _calc(eng, "a = atan(1); a * 180 / pi")["bound_vars"]["a"]["unit"] == "rad"
    assert "unit" not in _calc(eng, "atan(1) * 180 / pi")
    assert "unit" not in _calc(eng, "tanh(1)")


def test_atan2_covers_every_quadrant_and_cancels_units(eng):
    _let(eng, "dy", -3.0, unit="cm", err=0.1)
    _let(eng, "dx", -4.0, unit="cm", err=0.2)
    res = _calc(eng, "atan2(dy, dx)")
    assert math.isclose(res["value"], math.atan2(-3.0, -4.0), rel_tol=1e-15)
    expected = math.hypot(0.04 / 0.0025 * 0.001, 0.03 / 0.0025 * 0.002)
    assert math.isclose(res["err_rss"], expected, rel_tol=1e-12), res
    assert _calc(eng, "atan2(dy, 1)")["code"] == "ERR_DIMENSION_MISMATCH"


def test_min_and_max_keep_unit_and_uncertainty(eng):
    _let(eng, "a", 2.0, unit="m", err=0.1)
    _let(eng, "b", 300.0, unit="cm", err=2.0)
    low, high = _calc(eng, "min(a, b)"), _calc(eng, "max(a, b, a)")
    assert (low["value"], low["unit"], low["err_rss"]) == (2.0, "m", 0.1)
    assert (high["value"], high["unit"], high["err_rss"]) == (3.0, "m", 0.02)
    assert _calc(eng, "max(4, 7, 5)")["value"] == 7.0
    assert _calc(eng, "min(a, 1)")["code"] == "ERR_DIMENSION_MISMATCH"
    _let(eng, "c", 2.0, unit="m", err=0.1)
    tie = _calc(eng, "min(a, c)")  # the smaller of two equal readings
    assert math.isclose(tie["err_rss"], 0.1 * math.sqrt(1 - 1 / math.pi), rel_tol=0.01), tie


def test_names_from_other_languages_get_the_right_name(eng):
    for wrong, right in [("arcsin(1)", "asin"), ("arctan2(1, 2)", "atan2"), ("ln(2)", "log"), ("factorial(5)", "gamma(n + 1)")]:
        res = _calc(eng, wrong)
        assert res["code"] == "ERR_SYNTAX" and right in res["error"], res
