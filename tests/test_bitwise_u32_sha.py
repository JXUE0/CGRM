"""Tests for 32-bit unsigned bitwise AST operators and exact FIPS 180-4 SHA-256 execution in CGRM."""
import hashlib
import json

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def _num(v: int) -> dict:
    return {"t": "num", "v": float(v)}


def _var(name: str) -> dict:
    return {"t": "var", "name": name}


def _un(op: str, a: dict) -> dict:
    return {"t": "un", "op": op, "a": a}


def _bin(op: str, a: dict, b: dict) -> dict:
    return {"t": "bin", "op": op, "a": a, "b": b}


def test_bitwise_u32_primitives_and_hex_trace():
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    r_not = eng.execute_json(json.dumps({"op": "eval", "trace": True, "expr": _un("bit_not", _num(0x510E527F))}))
    assert r_not["ok"] and r_not["hex"] == "0xaef1ad80"
    assert r_not["trace"][0]["path"] == "bitwise_u32"

    r_rot = eng.execute_json(json.dumps({"op": "eval", "expr": _bin("rotr32", _num(0x510E527F), _num(6))}))
    assert r_rot["ok"] and r_rot["hex"] == "0xfd443949"

    r_add = eng.execute_json(json.dumps({"op": "eval", "expr": _bin("add_mod32", _num(0xFFFFFFFF), _num(2))}))
    assert r_add["ok"] and r_add["value"] == 1.0 and r_add["hex"] == "0x00000001"

    # Guardrails: reject fractional or out-of-range u32 operands
    bad_frac = eng.execute_json(json.dumps({"op": "eval", "expr": _bin("bit_xor", _num(3), {"t": "num", "v": 1.5})}))
    assert bad_frac["ok"] is False and bad_frac["code"] == "ERR_DOMAIN"

    bad_neg = eng.execute_json(json.dumps({"op": "eval", "expr": _un("bit_not", {"t": "num", "v": -1})}))
    assert bad_neg["ok"] is False and bad_neg["code"] == "ERR_DOMAIN"


def test_sha256_round1_exact_via_cgrm_ast():
    """Verify FIPS 180-4 SHA-256 Round 0 on 'abc' block via CGRM's AST."""
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    init = {
        "a": 0x6A09E667, "b": 0xBB67AE85, "c": 0x3C6EF372, "d": 0xA54FF53A,
        "e": 0x510E527F, "f": 0x9B05688C, "g": 0x1F83D9AB, "h": 0x5BE0CD19,
        "k0": 0x428A2F98, "w0": 0x61626380,
    }
    for name, val in init.items():
        assert eng.execute_json(json.dumps({"op": "assert", "s": name, "r": "value", "o": val}))["ok"]

    s1 = _bin("bit_xor", _bin("bit_xor", _bin("rotr32", _var("e"), _num(6)), _bin("rotr32", _var("e"), _num(11))), _bin("rotr32", _var("e"), _num(25)))
    ch = _bin("bit_xor", _bin("bit_and", _var("e"), _var("f")), _bin("bit_and", _un("bit_not", _var("e")), _var("g")))
    t1 = _bin("add_mod32", _bin("add_mod32", _bin("add_mod32", _bin("add_mod32", _var("h"), s1), ch), _var("k0")), _var("w0"))

    s0 = _bin("bit_xor", _bin("bit_xor", _bin("rotr32", _var("a"), _num(2)), _bin("rotr32", _var("a"), _num(13))), _bin("rotr32", _var("a"), _num(22)))
    maj = _bin("bit_xor", _bin("bit_xor", _bin("bit_and", _var("a"), _var("b")), _bin("bit_and", _var("a"), _var("c"))), _bin("bit_and", _var("b"), _var("c")))
    t2 = _bin("add_mod32", s0, maj)

    a1_res = eng.execute_json(json.dumps({"op": "eval", "expr": _bin("add_mod32", t1, t2)}))
    e1_res = eng.execute_json(json.dumps({"op": "eval", "expr": _bin("add_mod32", _var("d"), t1)}))
    assert a1_res["ok"] and a1_res["hex"] == "0x5d6aebcd"
    assert e1_res["ok"] and e1_res["hex"] == "0xfa2a4622"


def test_full_64_round_sha256_abc_matches_nist_hashlib():
    """Execute all 64 FIPS 180-4 compression rounds for 'abc' through CGRM AST and match hashlib.sha256."""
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
    # Padded 512-bit message block for b"abc"
    W = [0x61626380] + [0] * 14 + [24]
    for i in range(16, 64):
        s0 = ((W[i - 15] >> 7) | (W[i - 15] << 25)) ^ ((W[i - 15] >> 18) | (W[i - 15] << 14)) ^ (W[i - 15] >> 3)
        s1 = ((W[i - 2] >> 17) | (W[i - 2] << 15)) ^ ((W[i - 2] >> 19) | (W[i - 2] << 13)) ^ (W[i - 2] >> 10)
        W.append((W[i - 16] + (s0 & 0xFFFFFFFF) + W[i - 7] + (s1 & 0xFFFFFFFF)) & 0xFFFFFFFF)

    a, b, c, d, e, f, g, h = H
    for i in range(64):
        s1 = _bin("bit_xor", _bin("bit_xor", _bin("rotr32", _num(e), _num(6)), _bin("rotr32", _num(e), _num(11))), _bin("rotr32", _num(e), _num(25)))
        ch = _bin("bit_xor", _bin("bit_and", _num(e), _num(f)), _bin("bit_and", _un("bit_not", _num(e)), _num(g)))
        t1 = _bin("add_mod32", _bin("add_mod32", _bin("add_mod32", _bin("add_mod32", _num(h), s1), ch), _num(K[i])), _num(W[i]))
        s0 = _bin("bit_xor", _bin("bit_xor", _bin("rotr32", _num(a), _num(2)), _bin("rotr32", _num(a), _num(13))), _bin("rotr32", _num(a), _num(22)))
        maj = _bin("bit_xor", _bin("bit_xor", _bin("bit_and", _num(a), _num(b)), _bin("bit_and", _num(a), _num(c))), _bin("bit_and", _num(b), _num(c)))
        t2 = _bin("add_mod32", s0, maj)

        a_new = int(eng.execute_json(json.dumps({"op": "eval", "expr": _bin("add_mod32", t1, t2)}))["value"])
        e_new = int(eng.execute_json(json.dumps({"op": "eval", "expr": _bin("add_mod32", _num(d), t1)}))["value"])
        h, g, f, e, d, c, b, a = g, f, e, e_new, c, b, a, a_new

    digest = "".join(f"{(H[idx] + v) & 0xFFFFFFFF:08x}" for idx, v in enumerate([a, b, c, d, e, f, g, h]))
    assert digest == hashlib.sha256(b"abc").hexdigest()


def test_eval_bind_chains_flat_steps_for_sha256_and_rejects_bool_bind():
    eng = CGRMEngine(CGRMCompleteModel(dim=32))
    init = {
        "a": 0x6A09E667, "b": 0xBB67AE85, "c": 0x3C6EF372, "d": 0xA54FF53A,
        "e": 0x510E527F, "f": 0x9B05688C, "g": 0x1F83D9AB, "h": 0x5BE0CD19,
        "k0": 0x428A2F98, "w0": 0x61626380,
    }
    for k, v in init.items():
        assert eng.execute_json(json.dumps({"op": "assert", "s": k, "r": "value", "o": v}))["ok"]

    steps = [
        ("s1", _bin("bit_xor", _bin("bit_xor", _bin("rotr32", _var("e"), _num(6)), _bin("rotr32", _var("e"), _num(11))), _bin("rotr32", _var("e"), _num(25)))),
        ("ch", _bin("bit_xor", _bin("bit_and", _var("e"), _var("f")), _bin("bit_and", _un("bit_not", _var("e")), _var("g")))),
        ("t1", _bin("add_mod32", _bin("add_mod32", _bin("add_mod32", _bin("add_mod32", _var("h"), _var("s1")), _var("ch")), _var("k0")), _var("w0"))),
        ("s0", _bin("bit_xor", _bin("bit_xor", _bin("rotr32", _var("a"), _num(2)), _bin("rotr32", _var("a"), _num(13))), _bin("rotr32", _var("a"), _num(22)))),
        ("maj", _bin("bit_xor", _bin("bit_xor", _bin("bit_and", _var("a"), _var("b")), _bin("bit_and", _var("a"), _var("c"))), _bin("bit_and", _var("b"), _var("c")))),
        ("t2", _bin("add_mod32", _var("s0"), _var("maj"))),
        ("a1", _bin("add_mod32", _var("t1"), _var("t2"))),
        ("e1", _bin("add_mod32", _var("d"), _var("t1"))),
    ]
    out_map = {}
    for var_name, expr in steps:
        res = eng.execute_json(json.dumps({"op": "eval", "bind": var_name, "expr": expr}))
        assert res["ok"] and res["bound"] == var_name
        out_map[var_name] = res["hex"]

    assert out_map["a1"] == "0x5d6aebcd"
    assert out_map["e1"] == "0xfa2a4622"

    # Binding a boolean result must fail with ERR_DOMAIN
    bad = eng.execute_json(json.dumps({"op": "eval", "bind": "flag", "expr": _bin("eq", _num(1), _num(1))}))
    assert bad["ok"] is False and bad["code"] == "ERR_DOMAIN"
