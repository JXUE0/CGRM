"""Tests for CGRM Phase 1 Scientific Kernel: SI Units, CODATA 2022, Periodic Table, and Dual Solvers."""
from __future__ import annotations

import json
import math

import pytest

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


@pytest.fixture
def eng() -> CGRMEngine:
    return CGRMEngine(CGRMCompleteModel(dim=16))


def _exec(eng: CGRMEngine, payload: dict) -> dict:
    return eng.execute_json(json.dumps(payload))


def test_si_pendulum_with_unit_conversion_and_dual_error(eng: CGRMEngine) -> None:
    r1 = _exec(eng, {"op": "assert", "s": "L", "r": "length", "o": 145.0, "err": 0.4, "unit": "cm"})
    assert r1["ok"] and math.isclose(r1["value"], 1.45, rel_tol=1e-12)
    assert math.isclose(r1["err"], 0.004, rel_tol=1e-12)
    assert r1["unit"] == "m"

    r2 = _exec(eng, {"op": "assert", "s": "g", "r": "accel", "o": 9.80665, "err": 0.005, "unit": "m/s^2"})
    assert r2["ok"] and r2["unit"] == "m/s^2"

    res = _exec(eng, {"op": "eval", "code": "2 * pi * sqrt(L / g)"})
    assert res["ok"]
    assert res["kind"] == "dual"
    assert res["unit"] == "s"
    expected_t = 2.0 * math.pi * math.sqrt(1.45 / 9.80665)
    assert math.isclose(res["value"], expected_t, rel_tol=1e-12)
    assert res["err_rss"] > 0.0


def test_dimension_mismatch_blocks_invalid_physics(eng: CGRMEngine) -> None:
    _exec(eng, {"op": "assert", "s": "d", "r": "dist", "o": 10.0, "unit": "m"})
    _exec(eng, {"op": "assert", "s": "t", "r": "time", "o": 2.0, "unit": "s"})

    # Adding meters + seconds -> ERR_DIMENSION_MISMATCH
    r_add = _exec(eng, {"op": "eval", "code": "d + t"})
    assert not r_add["ok"] and r_add["code"] == "ERR_DIMENSION_MISMATCH"

    # Transcendental on dimensional quantity -> ERR_DIMENSION_MISMATCH
    r_exp = _exec(eng, {"op": "eval", "code": "exp(d)"})
    assert not r_exp["ok"] and r_exp["code"] == "ERR_DIMENSION_MISMATCH"

    # Odd-exponent sqrt -> ERR_DIMENSION_MISMATCH
    r_sqrt = _exec(eng, {"op": "eval", "code": "sqrt(d)"})
    assert not r_sqrt["ok"] and r_sqrt["code"] == "ERR_DIMENSION_MISMATCH"

    # Comparing meters < seconds -> ERR_DIMENSION_MISMATCH
    r_cmp = _exec(eng, {"op": "eval", "code": "d < t"})
    assert not r_cmp["ok"] and r_cmp["code"] == "ERR_DIMENSION_MISMATCH"


def test_physical_bound_blocks_negative_kelvin(eng: CGRMEngine) -> None:
    r_k = _exec(eng, {"op": "assert", "s": "T1", "r": "temp", "o": -5.0, "unit": "K"})
    assert not r_k["ok"] and r_k["code"] == "ERR_PHYSICAL_BOUND"

    r_c = _exec(eng, {"op": "assert", "s": "T2", "r": "temp", "o": -280.0, "unit": "degC"})
    assert not r_c["ok"] and r_c["code"] == "ERR_PHYSICAL_BOUND"

    r_ok = _exec(eng, {"op": "assert", "s": "T3", "r": "temp", "o": 25.0, "unit": "degC"})
    assert r_ok["ok"] and math.isclose(r_ok["value"], 298.15, rel_tol=1e-12)
    assert r_ok["unit"] == "K"


def test_codata_constants_and_uncertainty_propagation(eng: CGRMEngine) -> None:
    # Photon energy E = h * c / lambda for lambda = 500 nm
    _exec(eng, {"op": "assert", "s": "lam", "r": "wavelength", "o": 500.0, "unit": "nm"})
    r_e = _exec(eng, {"op": "eval", "code": "h_planck * c_0 / lam"})
    assert r_e["ok"] and r_e["unit"] == "J"
    expected_j = 6.62607015e-34 * 299792458.0 / 500e-9
    assert math.isclose(r_e["value"], expected_j, rel_tol=1e-12)

    # Gravitational force using G_grav automatically propagates CODATA uncertainty
    _exec(eng, {"op": "assert", "s": "m1", "r": "mass", "o": 1000.0, "unit": "kg"})
    _exec(eng, {"op": "assert", "s": "m2", "r": "mass", "o": 1000.0, "unit": "kg"})
    _exec(eng, {"op": "assert", "s": "dist", "r": "len", "o": 2.0, "unit": "m"})
    r_f = _exec(eng, {"op": "eval", "code": "G_grav * m1 * m2 / (dist ** 2)"})
    assert r_f["ok"] and r_f["kind"] == "dual" and r_f["unit"] == "N"
    assert r_f["err_rss"] > 0.0


def test_periodic_table_molar_mass_and_rms_gas_velocity(eng: CGRMEngine) -> None:
    # RMS speed of N2 gas at 25 degC: v_rms = sqrt(3 * R_gas * T / molar_mass(N2)) -> m/s
    _exec(eng, {"op": "assert", "s": "T", "r": "temp", "o": 25.0, "unit": "degC"})
    r_v = _exec(eng, {"op": "eval", "code": "sqrt(3 * R_gas * T / molar_mass(N2))"})
    assert r_v["ok"] and r_v["unit"] == "m/s"
    expected = math.sqrt(3.0 * 8.31446261815324 * 298.15 / (2 * 14.007e-3))
    assert math.isclose(r_v["value"], expected, rel_tol=1e-12)

    # Nested parentheses chemical formula: Ca(OH)2
    r_m = _exec(eng, {"op": "eval", "code": 'molar_mass("Ca(OH)2")'})
    assert r_m["ok"] and r_m["unit"] == "kg/mol"
    expected_caoh2 = (40.078 + 2 * (15.999 + 1.008)) * 1e-3
    assert math.isclose(r_m["value"], expected_caoh2, rel_tol=1e-12)


def test_dual_newton_solver_and_gauss_legendre_integrator(eng: CGRMEngine) -> None:
    # Kepler's equation: E - 0.2 * sin(E) - 1.0 = 0
    r_sol = _exec(eng, {"op": "eval", "code": "solve(x - 0.2 * sin(x) - 1.0, x, 1.0)"})
    assert r_sol["ok"] and r_sol["kind"] == "scalar"
    root = r_sol["value"]
    assert abs(root - 0.2 * math.sin(root) - 1.0) < 1e-13

    # Gaussian integral: int_0^1 exp(-x^2) dx = sqrt(pi)/2 * erf(1)
    r_int = _exec(eng, {"op": "eval", "code": "integrate(exp(-(x ** 2)), x, 0, 1)"})
    assert r_int["ok"] and r_int["kind"] == "scalar"
    expected_int = 0.5 * math.sqrt(math.pi) * math.erf(1.0)
    assert abs(r_int["value"] - expected_int) < 1e-13

    # pH via log10 + tan
    r_ph = _exec(eng, {"op": "eval", "code": "-log10(1e-4)"})
    assert r_ph["ok"] and math.isclose(r_ph["value"], 4.0, rel_tol=1e-12)
    r_tan = _exec(eng, {"op": "eval", "code": "tan(pi / 4)"})
    assert r_tan["ok"] and math.isclose(r_tan["value"], 1.0, rel_tol=1e-12)


# NIST, "Fundamental Physical Constants, Complete Listing, 2022 CODATA adjustment"
# https://physics.nist.gov/cuu/Constants/Table/allascii.txt
@pytest.mark.parametrize(
    "name, value, err",
    [
        ("m_e", 9.1093837139e-31, 2.8e-40),
        ("m_p", 1.67262192595e-27, 5.2e-37),
        ("eps_0", 8.8541878188e-12, 1.4e-21),
        ("mu_0", 1.25663706127e-6, 2.0e-16),
        ("G_grav", 6.67430e-11, 1.5e-15),
    ],
)
def test_measured_constants_match_the_2022_adjustment(eng: CGRMEngine, name: str, value: float, err: float) -> None:
    res = _exec(eng, {"op": "eval", "code": name})
    assert res["value"] == value
    assert math.isclose(res["err_rss"], err, rel_tol=1e-12)


@pytest.mark.parametrize("unit", ["Da", "amu"])
def test_atomic_mass_unit_matches_the_2022_adjustment(eng: CGRMEngine, unit: str) -> None:
    assert _exec(eng, {"op": "assert", "s": "m", "r": "mass", "o": 1.0, "unit": unit})["value"] == 1.66053906892e-27


def test_vacuum_constants_are_consistent_with_the_speed_of_light(eng: CGRMEngine) -> None:
    res = _exec(eng, {"op": "eval", "code": "mu_0 * eps_0 * c_0**2"})
    assert math.isclose(res["value"], 1.0, rel_tol=1e-10)


@pytest.mark.parametrize(
    "cmd",
    [
        {"op": "assert", "s": "c_0", "r": "value", "o": 1.0, "unit": "m/s"},
        {"op": "eval", "code": "c_0 = 1"},
        {"op": "eval", "expr": {"t": "num", "v": 1}, "bind": "c_0"},
    ],
)
def test_built_in_constants_cannot_be_overwritten(eng: CGRMEngine, cmd: dict) -> None:
    res = _exec(eng, cmd)
    assert res["ok"] is False
    assert res["code"] == "ERR_DOMAIN"
    assert "'c_0'" in res["error"]
    assert _exec(eng, {"op": "eval", "code": "c_0"})["value"] == 299792458.0


def test_unit_on_a_relational_triple_is_an_error(eng: CGRMEngine) -> None:
    res = _exec(eng, {"op": "assert", "s": "agua", "r": "IsA", "o": "liquido", "unit": "kg"})
    assert res["ok"] is False
    assert res["code"] == "ERR_DOMAIN"


def test_counting_words_are_plain_numbers_and_times_have_names(eng: CGRMEngine) -> None:
    for word in ("count", "nuclei", "particles", "photon", "decays"):
        res = _exec(eng, {"op": "assert", "s": "n", "r": "v", "o": 1200, "err": 35, "unit": word})
        assert (res["ok"], res["value"]) == (True, 1200.0), word
    for word, seconds in (("minutes", 60.0), ("hours", 3600.0), ("d", 86400.0), ("days", 86400.0)):
        res = _exec(eng, {"op": "assert", "s": "t", "r": "v", "o": 1, "unit": word})
        assert (res["value"], res["unit"]) == (seconds, "s"), word
    assert _exec(eng, {"op": "eval", "code": "n + t"})["code"] == "ERR_DIMENSION_MISMATCH"
    for word in ("kcount", "apples", "parsec", "dd"):
        res = _exec(eng, {"op": "assert", "s": "x", "r": "v", "o": 1, "unit": word})
        assert res["code"] == "ERR_DIMENSION_MISMATCH", word
