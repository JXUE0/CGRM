"""Tests for CGRM's safe compact DSL compiler, indexed lookup, and bounded repeat loops."""
import hashlib
import json
import math

import pytest

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def test_dsl_math_and_dual_error_propagation():
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    eng.execute_json(json.dumps({"op": "assert", "s": "l", "r": "value", "o": 1.0, "err": 0.002}))
    eng.execute_json(json.dumps({"op": "assert", "s": "g", "r": "value", "o": 9.81, "err": 0.01}))

    res = eng.execute_json(json.dumps({
        "op": "eval",
        "code": "2 * 3.141592653589793 * sqrt(l / g)",
    }))
    assert res["ok"] and res["kind"] == "dual"
    t_exact = 2.0 * math.pi * math.sqrt(1.0 / 9.81)
    assert math.isclose(res["value"], t_exact, rel_tol=1e-14)
    assert math.isclose(res["err_rss"], t_exact * math.sqrt((0.002 / 2.0) ** 2 + (0.01 / (2.0 * 9.81)) ** 2), rel_tol=1e-14)


def test_dsl_hex_literals_and_variadic_add_mod32():
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    res = eng.execute_json(json.dumps({
        "op": "eval",
        "code": "add_mod32(0xffffffff, 1, 0x0000000a)",
    }))
    assert res["ok"] and res["value"] == 10.0 and res["hex"] == "0x0000000a"


def test_dsl_single_command_full_64_round_sha256_abc():
    """Execute ALL 64 rounds of FIPS 180-4 SHA-256('abc') in ONE single bounded repeat=64 DSL command."""
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    H = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
    K = [
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
        0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
        0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
        0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
        0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
        0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
        0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
    ]
    W = [0x61626380] + [0] * 14 + [24]
    for idx in range(16, 64):
        s0 = ((W[idx - 15] >> 7) | (W[idx - 15] << 25)) ^ ((W[idx - 15] >> 18) | (W[idx - 15] << 14)) ^ (W[idx - 15] >> 3)
        s1 = ((W[idx - 2] >> 17) | (W[idx - 2] << 15)) ^ ((W[idx - 2] >> 19) | (W[idx - 2] << 13)) ^ (W[idx - 2] >> 10)
        W.append((W[idx - 16] + (s0 & 0xFFFFFFFF) + W[idx - 7] + (s1 & 0xFFFFFFFF)) & 0xFFFFFFFF)

    for reg, val in zip("abcdefgh", H):
        eng.model.assert_scalar(reg, "value", val)
    for idx in range(64):
        eng.model.assert_scalar(f"k{idx}", "value", K[idx])
        eng.model.assert_scalar(f"w{idx}", "value", W[idx])

    code = (
        "s1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25); "
        "ch = (e & f) ^ (~e & g); "
        "t1 = add_mod32(h, s1, ch, k[i], w[i]); "
        "s0 = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22); "
        "maj = (a & b) ^ (a & c) ^ (b & c); "
        "t2 = add_mod32(s0, maj); "
        "h = g; g = f; f = e; e = add_mod32(d, t1); "
        "d = c; c = b; b = a; a = add_mod32(t1, t2)"
    )
    res = eng.execute_json(json.dumps({"op": "eval", "repeat": 64, "code": code}))
    assert res["ok"] is True
    assert res["iterations"] == 64

    final_regs = [int(eng.model.scalar_store[r][1]) for r in "abcdefgh"]
    digest = "".join(f"{(H[idx] + v) & 0xFFFFFFFF:08x}" for idx, v in enumerate(final_regs))
    assert digest == hashlib.sha256(b"abc").hexdigest()


def test_dsl_security_and_bounds_guardrails():
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    # Arbitrary Python calls must be rejected cleanly with ERR_SYNTAX
    bad_call = eng.execute_json(json.dumps({"op": "eval", "code": "__import__('os').system('echo hi')"}))
    assert bad_call["ok"] is False and bad_call["code"] == "ERR_SYNTAX"

    # Unbounded repeat > 1024 rejected at schema level
    bad_rep = eng.execute_json(json.dumps({"op": "eval", "repeat": 5000, "code": "1 + 1"}))
    assert bad_rep["ok"] is False and bad_rep["code"] == "ERR_SYNTAX"

    # Both expr and code rejected
    bad_both = eng.execute_json(json.dumps({"op": "eval", "code": "1+1", "expr": {"t": "num", "v": 1}}))
    assert bad_both["ok"] is False and bad_both["code"] == "ERR_SYNTAX"


@pytest.mark.parametrize(
    "code",
    [
        "(" * 1000 + "1" + ")" * 1000,
        "sqrt(" * 600 + "1" + ")" * 600,
        "-" * 4000 + "1",
        "**".join(["1"] * 1000),
        "k[" * 1000 + "0" + "]" * 1000,
        "+".join(["1"] * 2000),
    ],
    ids=["parentheses", "calls", "signs", "powers", "indexes", "long sum"],
)
def test_too_complex_expression_is_an_error_and_not_a_crash(code):
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    res = eng.execute_json(json.dumps({"op": "eval", "code": code}))
    assert res["ok"] is False
    assert res["code"] == "ERR_SYNTAX"
    assert "limit" in res["error"]
    assert eng.execute_json(json.dumps({"op": "eval", "code": "1 + 1"}))["value"] == 2.0


@pytest.mark.parametrize(
    "code, expected",
    [
        ("(" * 60 + "1" + ")" * 60, 1.0),
        ("sqrt(" * 60 + "1" + ")" * 60, 1.0),
        ("+".join(["1"] * 250), 250.0),
        ("; ".join(["1 + 1"] * 500), 2.0),
    ],
    ids=["parentheses", "calls", "long sum", "many statements"],
)
def test_expression_inside_the_limits_still_works(code, expected):
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    assert eng.execute_json(json.dumps({"op": "eval", "code": code}))["value"] == expected
