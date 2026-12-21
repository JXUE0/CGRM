import json
import struct

import torch
import torch.nn.functional as F

from cgrm_engine import CGRMEngine
from cgrm_model import CGRMCompleteModel
from cgrm_schema import CGRMError, validate_command


def test_unary_binary_op_mismatch_gives_specific_hint():
    bad_un = json.dumps(
        {
            "op": "eval",
            "expr": {"t": "un", "op": "pow", "a": {"t": "num", "v": 2}, "b": {"t": "num", "v": 3}},
        }
    )
    res_un = validate_command(bad_un, known_entities=set(), known_relations=set())
    assert isinstance(res_un, CGRMError)
    assert res_un.code == "ERR_SYNTAX"
    assert '"bin"' in (res_un.hint or "") and "pow" in (res_un.hint or "")

    bad_bin = json.dumps(
        {
            "op": "eval",
            "expr": {"t": "bin", "op": "neg", "a": {"t": "num", "v": 2}, "b": {"t": "num", "v": 3}},
        }
    )
    res_bin = validate_command(bad_bin, known_entities=set(), known_relations=set())
    assert isinstance(res_bin, CGRMError)
    assert res_bin.code == "ERR_SYNTAX"
    assert '"un"' in (res_bin.hint or "") and "neg" in (res_bin.hint or "")


def test_verify_replay_byte_exact_and_catches_one_bit_flip():
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(42)
    vault = {
        w: F.normalize(torch.randn(16, generator=gen), dim=0)
        for w in ("a", "b", "c", "d", "e", "f")
    }
    model.load_brain({"dim": 16, "vault": vault, "rotors": {}, "axioms_index": {}})
    eng = CGRMEngine(model)

    for s, o in (("a", "b"), ("c", "d"), ("e", "f")):
        r = eng.execute_json(json.dumps({"op": "assert", "s": s, "r": "Causes", "o": o}))
        assert r["ok"] is True

    # Byte-exact replay passes
    v_ok = eng.execute_json(json.dumps({"op": "state", "action": "verify"}))
    assert v_ok["ok"] is True
    assert v_ok["verified"] is True
    assert v_ok["replay_steps"] == 3
    assert len(v_ok["state_sha256"]) == 64

    # Boros-style 1-bit flip in W_fast_64[0, 0] (flip LSB of float64)
    val = float(model.W_fast_64[0, 0].item())
    bits = struct.unpack("<Q", struct.pack("<d", val))[0]
    tampered = struct.unpack("<d", struct.pack("<Q", bits ^ 1))[0]
    model.W_fast_64[0, 0] = tampered

    v_tampered = eng.execute_json(json.dumps({"op": "state", "action": "verify"}))
    assert v_tampered["ok"] is True
    assert v_tampered["verified"] is False
    assert v_tampered["w_fast_match"] is False
