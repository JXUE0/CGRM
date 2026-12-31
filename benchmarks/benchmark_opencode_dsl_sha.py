"""OpenCode benchmark: 2-round AND FULL 64-round SHA-256('abc') in O(1) tokens using CGRM Compact DSL + repeat."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from benchmarks.benchmark_opencode_hard import OpenCodeLLM, _bit_errors, mini_sha256_rounds
from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from turn import run_turn  # noqa: E402

MODELS = [
    "opencode/deepseek-v4.1-flash-free",
    "opencode/mimo-v2.6-flash-free",
]

H0 = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
K64 = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]


def _seed_sha256_abc(eng: CGRMEngine) -> None:
    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    W = [0x61626380] + [0] * 14 + [24]
    for i in range(16, 64):
        s0 = ((W[i - 15] >> 7) | (W[i - 15] << 25)) ^ ((W[i - 15] >> 18) | (W[i - 15] << 14)) ^ (W[i - 15] >> 3)
        s1 = ((W[i - 2] >> 17) | (W[i - 2] << 15)) ^ ((W[i - 2] >> 19) | (W[i - 2] << 13)) ^ (W[i - 2] >> 10)
        W.append((W[i - 16] + (s0 & 0xFFFFFFFF) + W[i - 7] + (s1 & 0xFFFFFFFF)) & 0xFFFFFFFF)
    for reg, val in zip("abcdefgh", H0):
        eng.model.assert_scalar(reg, "value", val)
    for i in range(64):
        eng.model.assert_scalar(f"k{i}", "value", K64[i])
        eng.model.assert_scalar(f"w{i}", "value", W[i])


def run_for_model(model_id: str) -> dict[str, Any]:
    print(f"\n{'='*86}\nMODEL (COMPACT DSL + repeat): {model_id}\n{'='*86}", flush=True)
    llm = OpenCodeLLM(model_id, timeout=90)
    eng = CGRMEngine(CGRMCompleteModel(dim=32))

    # --- Test 1: 2 rounds of SHA-256 in ONE DSL command (repeat=2) ---
    t2 = mini_sha256_rounds(2)
    _seed_sha256_abc(eng)
    p_r2 = (
        "Los registros a..h y los arreglos k[0..63] y w[0..63] de SHA-256('abc') ya están cargados en CGRM.\n"
        "Usa UN SOLO comando {\"op\":\"eval\",\"repeat\":2,\"code\":\"...\"} en el DSL compacto para ejecutar exactamente 2 rondas de compresión SHA-256 "
        "(actualizando h=g; g=f; f=e; e=add_mod32(d,t1); d=c; c=b; b=a; a=add_mod32(t1,t2) en cada iteración i=0..1 usando k[i] y w[i]).\n"
        "Reporta los valores hex finales de a y e."
    )
    llm.reset()
    o2 = run_turn(p_r2, eng, [], llm_fn=llm, max_retries=2)
    a2_hex = f"{int(eng.model.scalar_store['a'][1]) & 0xFFFFFFFF:08x}"
    e2_hex = f"{int(eng.model.scalar_store['e'][1]) & 0xFFFFFFFF:08x}"
    r2_err = _bit_errors(a2_hex, t2["a"]) + _bit_errors(e2_hex, t2["e"])
    r2_ok = r2_err == 0
    r2_tok, r2_s, r2_cgrm, r2_ret = llm.total_gen_tokens, round((llm.ms + o2["cgrm_ms"]) / 1000.0, 2), round(o2["cgrm_ms"], 2), o2["retries"]
    print(
        f"[C1. SHA-256 (2 rounds) via DSL repeat=2] (exact a=0x{t2['a']:08x}, e=0x{t2['e']:08x})\n"
        f"  DSL  : {'OK' if r2_ok else 'FAIL'} | a=0x{a2_hex}, e=0x{e2_hex} (bit_err={r2_err}/64) | "
        f"{r2_tok} tok | {r2_s:.2f}s (CGRM {r2_cgrm:.2f}ms, retries={r2_ret})",
        flush=True,
    )

    # --- Test 2: ALL 64 ROUNDS of real NIST SHA-256('abc') in ONE DSL command (repeat=64)! ---
    expected_digest = hashlib.sha256(b"abc").hexdigest()
    _seed_sha256_abc(eng)
    p_r64 = (
        "Los registros a..h y los arreglos k[0..63] y w[0..63] de SHA-256('abc') ya están cargados en CGRM.\n"
        "Usa UN SOLO comando {\"op\":\"eval\",\"repeat\":64,\"code\":\"...\"} en el DSL compacto para ejecutar las 64 rondas completas de compresión SHA-256 "
        "(actualizando h=g; g=f; f=e; e=add_mod32(d,t1); d=c; c=b; b=a; a=add_mod32(t1,t2) en cada iteración i=0..63 usando k[i] y w[i]).\n"
        "Reporta los valores hex finales de a y e."
    )
    llm.reset()
    o64 = run_turn(p_r64, eng, [], llm_fn=llm, max_retries=2)
    final_regs = [int(eng.model.scalar_store[r][1]) & 0xFFFFFFFF for r in "abcdefgh"]
    digest = "".join(f"{(H0[idx] + v) & 0xFFFFFFFF:08x}" for idx, v in enumerate(final_regs))
    r64_ok = digest == expected_digest
    r64_tok, r64_s, r64_cgrm, r64_ret = llm.total_gen_tokens, round((llm.ms + o64["cgrm_ms"]) / 1000.0, 2), round(o64["cgrm_ms"], 2), o64["retries"]
    print(
        f"[C2. FULL 64-ROUND SHA-256('abc') via DSL repeat=64]\n"
        f"  EXACT: {expected_digest}\n"
        f"  DSL  : {'OK' if r64_ok else 'FAIL'} | {digest}\n"
        f"  STATS: {r64_tok} tok | {r64_s:.2f}s (CGRM {r64_cgrm:.2f}ms, retries={r64_ret})",
        flush=True,
    )

    return {
        "model": model_id,
        "r2_dsl": {"ok": r2_ok, "bit_err": r2_err, "tok": r2_tok, "s": r2_s, "cgrm_ms": r2_cgrm, "retries": r2_ret},
        "r64_sha256_abc": {"ok": r64_ok, "tok": r64_tok, "s": r64_s, "cgrm_ms": r64_cgrm, "retries": r64_ret},
    }


def main() -> None:
    out = [run_for_model(m) for m in MODELS]
    print("\nSUMMARY JSON:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
