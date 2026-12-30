"""Regression tests for silent wrong answers in the evaluation engine.

Every case here used to return ``ok: true`` with a wrong value. The same cases run against
the native core in ``cgrm-rs/tests/engine_correctness.rs``.
"""
import json
import math

import pytest

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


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


def _close(a: float, b: float, rel: float = 1e-12) -> bool:
    return math.isclose(a, b, rel_tol=rel)


# --- 1. Numeric variable names are case-sensitive ---------------------------------------


def test_names_that_differ_only_in_case_are_different_variables(eng):
    _let(eng, "M", 5.972e24, unit="kg")
    _let(eng, "m", 70.0, unit="kg")
    _let(eng, "R", 6.371e6, unit="m")
    res = _calc(eng, "6.6743e-11 * M * m / R**2")
    assert _close(res["value"], 6.6743e-11 * 5.972e24 * 70.0 / 6.371e6**2)


def test_binding_a_name_keeps_the_other_case(eng):
    _let(eng, "T", 300.0, unit="K")
    assert _calc(eng, "t = 5")["ok"]
    res = _calc(eng, "T")
    assert (res["value"], res["unit"]) == (300.0, "K")


@pytest.mark.parametrize(
    "cmd",
    [
        {"op": "eval", "code": "2 * m"},
        {"op": "eval", "expr": {"t": "var", "name": "m"}},
    ],
)
def test_wrong_case_is_an_error_that_suggests_the_declared_name(eng, cmd):
    _let(eng, "M", 10.0)
    res = _run(eng, cmd)
    assert res["ok"] is False
    assert "'M'" in res["error"]


def test_wrong_case_of_a_constant_suggests_the_constant(eng):
    res = _calc(eng, "2 * K_B")
    assert res["ok"] is False
    assert "'k_B'" in res["error"]


def test_scalar_named_like_a_concept_can_still_be_queried_with_its_facts(eng):
    assert _run(eng, {"op": "assert", "s": "masa", "r": "IsA", "o": "magnitud"})["ok"]
    _let(eng, "Masa", 3.0)
    res = _run(eng, {"op": "query", "s": "Masa", "r": "?", "o": "?", "top_k": 10})
    found = [m["o"] for m in res["matches"]]
    assert 3.0 in found and "magnitud" in found


# --- 2. `i` is the loop counter only inside a loop --------------------------------------


def test_i_outside_a_loop_is_the_declared_variable(eng):
    _let(eng, "i", 2.0, unit="A")
    _let(eng, "R", 10.0, unit="ohm")
    res = _calc(eng, "i * R")
    assert (res["value"], res["unit"]) == (20.0, "V")


def test_i_outside_a_loop_is_undefined_when_not_declared(eng):
    res = _calc(eng, "i + 1")
    assert res["ok"] is False
    assert "repeat" in res["error"]


def test_i_still_counts_iterations_inside_a_loop(eng):
    _let(eng, "total", 0.0)
    assert _close(_calc(eng, "total = total + i", repeat=5)["value"], 10.0)


# --- 3. Bound results keep their correlation with the measured variables ----------------


def test_assigned_copy_minus_its_source_has_no_uncertainty(eng):
    _let(eng, "L", 1.0, err=0.5, unit="m")
    res = _calc(eng, "a = L; a - L")
    assert res["value"] == 0.0
    assert res.get("err_rss", 0.0) == 0.0


def test_bind_field_keeps_correlation(eng):
    _let(eng, "L", 3.0, err=0.5)
    var = {"t": "var", "name": "L"}
    bound = _run(eng, {"op": "eval", "expr": {"t": "bin", "op": "mul", "a": var, "b": var}, "bind": "sq"})
    assert bound["bound"] == "sq"
    res = _calc(eng, "sq / L")
    assert _close(res["value"], 3.0)
    assert _close(res["err_rss"], 0.5)
    assert res["partials"] == {"L": 1.0}


def test_correlation_survives_several_steps(eng):
    _let(eng, "V", 12.0, err=0.1)
    _let(eng, "R", 4.0, err=0.05)
    steps = _calc(eng, "I_c = V / R; P = V * I_c; P")
    direct = _calc(eng, "V**2 / R")
    assert _close(steps["value"], direct["value"])
    assert _close(steps["err_rss"], direct["err_rss"])


def test_new_measurement_does_not_change_results_bound_from_the_old_one(eng):
    _let(eng, "L", 10.0, err=1.0)
    assert _calc(eng, "a = 2 * L")["ok"]
    _let(eng, "L", 5.0, err=0.1)
    assert _close(_calc(eng, "a")["err_rss"], 2.0)
    res = _calc(eng, "a - 2 * L")
    assert _close(res["value"], 10.0)
    assert _close(res["err_rss"], math.hypot(2.0, 0.2))


def test_repeating_the_same_measurement_keeps_the_correlation(eng):
    _let(eng, "L", 10.0, err=1.0)
    assert _calc(eng, "a = 2 * L")["ok"]
    _let(eng, "L", 10.0, err=1.0)
    assert _calc(eng, "a - 2 * L").get("err_rss", 0.0) == 0.0


def test_reassigning_a_variable_from_itself_keeps_its_uncertainty(eng):
    _let(eng, "L", 10.0, err=1.0)
    assert _calc(eng, "b = L; L = L * 2")["ok"]
    assert _close(_calc(eng, "L")["err_rss"], 2.0)
    assert _calc(eng, "L - 2 * b").get("err_rss", 0.0) == 0.0


# --- 4. solve() converges relative to the scale of the problem --------------------------


def test_solve_with_small_coefficients_finds_the_root(eng):
    assert _close(_calc(eng, "solve(1e-20*x - 5e-20, x, 1)")["value"], 5.0)


def test_solve_finds_a_small_root(eng):
    assert _close(_calc(eng, "solve(x**2 - 1e-30, x, 1)")["value"], 1e-15)


def test_solve_finds_an_expanded_double_root(eng):
    res = _calc(eng, "solve(x**2 - 2.2*x + 1.21, x, 3)")
    assert res["ok"], res
    assert math.isclose(res["value"], 1.1, abs_tol=1e-6)


def test_solve_rejects_an_equation_without_a_root(eng):
    for code in ("solve(1e-20*x**2 + 1e-20, x, 1)", "solve(exp(-x), x, 1)"):
        res = _calc(eng, code)
        assert res["ok"] is False, (code, res)
        assert res["code"] == "ERR_DOMAIN"


# --- 5. == has no absolute tolerance ----------------------------------------------------


@pytest.mark.parametrize("code", ["m_e == m_p", "h_planck == 2*h_planck", "1e-15 == 3e-15", "1e-13 == 0"])
def test_different_small_values_are_not_equal(eng, code):
    assert _calc(eng, code)["value"] is False


@pytest.mark.parametrize("code", ["0.1 + 0.2 == 0.3", "h_planck == h_planck", "0 == 0", "1e-30 == 1.0000000000001e-30"])
def test_values_equal_up_to_rounding_are_equal(eng, code):
    assert _calc(eng, code)["value"] is True


# --- 6. integrate() and solve() keep units and uncertainty ------------------------------


def test_integrate_keeps_unit_and_uncertainty(eng):
    _let(eng, "F", 5.0, err=0.1, unit="N")
    res = _calc(eng, "integrate(F*x, x, 0, 1)")
    assert _close(res["value"], 2.5)
    assert _close(res["err_rss"], 0.05)
    assert res["unit"] == "N"


def test_integrate_propagates_uncertain_bounds(eng):
    _let(eng, "b", 2.0, err=0.1)
    res = _calc(eng, "integrate(x**2, x, 0, b)")
    assert _close(res["value"], 8.0 / 3.0)
    assert _close(res["err_rss"], 0.4)


def test_solve_propagates_uncertainty(eng):
    _let(eng, "A", 4.0, err=0.4)
    res = _calc(eng, "solve(x**2 - A, x, 1)")
    assert _close(res["value"], 2.0)
    assert _close(res["err_rss"], 0.1)
    assert set(res["partials"]) == {"A"}


def test_nested_solve_keeps_the_outer_derivative(eng):
    # y(x) = x**2 through an inner solve, then y(x) = 9
    res = _calc(eng, "solve(solve(y - x**2, y, 1) - 9, x, 1)")
    assert res["ok"], res
    assert _close(res["value"], 3.0)


# --- 7. integrate() rejects integrals that do not converge ------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "integrate(1/x**2, x, -1, 1)",
        "integrate(1/x, x, 0, 1)",
        "integrate(1/x, x, -1, 1)",
        "integrate(1/(x-0.3), x, 0, 1)",
    ],
)
def test_divergent_integral_is_an_error(eng, code):
    res = _calc(eng, code)
    assert res["ok"] is False
    assert res["code"] == "ERR_DOMAIN"


@pytest.mark.parametrize(
    "code, expected",
    [
        ("integrate(1/sqrt(x), x, 0, 1)", 2.0),
        ("integrate(log(x), x, 0, 1)", -1.0),
        ("integrate(sin(200*x), x, 0, 1)", (1.0 - math.cos(200.0)) / 200.0),
        ("integrate(1e-30*x, x, 0, 1)", 5e-31),
        ("integrate(x**2, x, 1, 0)", -1.0 / 3.0),
    ],
)
def test_convergent_integral_is_accurate(eng, code, expected):
    res = _calc(eng, code)
    assert res["ok"], res
    assert _close(res["value"], expected, rel=1e-9)


def test_integral_that_cancels_to_zero_converges(eng):
    res = _calc(eng, "integrate(sin(x), x, -1, 1)")
    assert res["ok"], res
    assert abs(res["value"]) < 1e-15


# --- 8. Temperature differences ---------------------------------------------------------


def test_heating_water_with_a_temperature_difference(eng):
    _let(eng, "m", 1.0, unit="kg")
    _let(eng, "c", 4186.0, unit="J/(kg*K)")
    assert _let(eng, "dT", 10.0, unit="delta_degC")["value"] == 10.0
    res = _calc(eng, "m * c * dT")
    assert _close(res["value"], 41860.0)
    assert res["unit"] == "J"


@pytest.mark.parametrize("unit", ["delta_degC", "delta_K"])
def test_temperature_difference_can_be_negative(eng, unit):
    res = _let(eng, "dT", -5.0, unit=unit)
    assert (res["value"], res["unit"]) == (-5.0, "K")


def test_temperature_difference_works_inside_a_compound_unit(eng):
    assert _let(eng, "k", 2.0, unit="W/(m*delta_degC)")["value"] == 2.0


def test_absolute_temperature_below_zero_points_to_the_difference_unit(eng):
    res = _run(eng, {"op": "assert", "s": "dT", "r": "value", "o": -5.0, "unit": "K"})
    assert res["code"] == "ERR_PHYSICAL_BOUND"
    assert "delta_K" in res["error"]


# --- 9. Addition and subtraction are plain IEEE-754 -------------------------------------


def test_integer_addition_is_exact(eng):
    assert _calc(eng, "1 + 2")["value"] == 3.0
    for a in range(0, 1000, 37):
        for b in range(0, 1000, 41):
            assert _calc(eng, f"{a} + {b}")["value"] == float(a + b)
            assert _calc(eng, f"{a} - {b}")["value"] == float(a - b)


def test_a_sum_can_feed_a_bitwise_operator(eng):
    assert _calc(eng, "(1 + 2) ^ 1")["value"] == 2.0
