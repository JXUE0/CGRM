"""OpenCode Mini-SHA-256 (1 round & 2 rounds) WITH CGRM u32 bitwise operators."""
from __future__ import annotations

import json
import re
from typing import Any

from benchmarks.benchmark_opencode_hard import OpenCodeLLM, _bit_errors, _extract_hex_word, mini_sha256_rounds
from cgrm import hybrid as cgrm_hybrid
from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

MODELS = [
    "opencode/deepseek-v4.1-flash-free",
    "opencode/mimo-v2.6-flash-free",
]

INIT_REGS = {
    "a": 0x6A09E667, "b": 0xBB67AE85, "c": 0x3C6EF372, "d": 0xA54FF53A,
    "e": 0x510E527F, "f": 0x9B05688C, "g": 0x1F83D9AB, "h": 0x5BE0CD19,
    "k0": 0x428A2F98, "w0": 0x61626380,
    "k1": 0x71374491, "w1": 0x00000000,
}


def _seed_regs(eng: CGRMEngine) -> None:
    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    for k, v in INIT_REGS.items():
        eng.execute_json(json.dumps({"op": "assert", "s": k, "r": "value", "o": v}))


def run_for_model(model_id: str) -> dict[str, Any]:
    print(f"\n{'='*86}\nMODEL (WITH CGRM u32 BITWISE): {model_id}\n{'='*86}", flush=True)
    llm = OpenCodeLLM(model_id, timeout=90)
    eng = CGRMEngine(CGRMCompleteModel(dim=32))

    t1 = mini_sha256_rounds(1)
    _seed_regs(eng)
    p1 = (
        "Las variables a, b, c, d, e, f, g, h, k0 y w0 ya están guardadas en memoria de CGRM con el estado inicial SHA-256.\n"
        "Usa eval con bit_xor, bit_and, bit_not, rotr32 y add_mod32 para calcular EXACTAMENTE la Ronda 0:\n"
        "S1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25); Ch = (e & f) ^ (bit_not(e) & g);\n"
        "T1 = add_mod32(h, S1, Ch, k0, w0); S0 = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22);\n"
        "Maj = (a & b) ^ (a & c) ^ (b & c); T2 = add_mod32(S0, Maj);\n"
        "Evalúa a1 = add_mod32(T1, T2) y e1 = add_mod32(d, T1).\n"
        "Termina con: a1=0xXXXXXXXX y e1=0xXXXXXXXX usando el campo hex devuelto por CGRM."
    )
    llm.reset()
    o1 = cgrm_hybrid.run_turn(p1, eng, [], llm_fn=llm, max_retries=2)
    hexes1 = [r["hex"] for r in o1["results"] if isinstance(r, dict) and "hex" in r]
    a1_hex = hexes1[-2][2:] if len(hexes1) >= 2 else _extract_hex_word(o1["reply"], "a1")
    e1_hex = hexes1[-1][2:] if len(hexes1) >= 2 else _extract_hex_word(o1["reply"], "e1")
    r1_err = _bit_errors(a1_hex, t1["a"]) + _bit_errors(e1_hex, t1["e"])
    r1_ok = r1_err == 0
    print(
        f"[B1. Mini-SHA-256 (1 round) + CGRM] (exact a1=0x{t1['a']:08x}, e1=0x{t1['e']:08x})\n"
        f"  CGRM : {'OK' if r1_ok else 'FAIL'} | a1=0x{a1_hex}, e1=0x{e1_hex} (bit_err={r1_err}/64) | "
        f"{llm.total_gen_tokens} tok | {(llm.ms+o1['cgrm_ms'])/1000:.2f}s (CGRM {o1['cgrm_ms']:.2f}ms, retries={o1['retries']})",
        flush=True,
    )

    return {
        "model": model_id,
        "round1_ok": r1_ok,
        "r1_bit_err": r1_err,
        "r1_tok": llm.total_gen_tokens,
        "r1_s": round((llm.ms + o1["cgrm_ms"]) / 1000.0, 2),
        "r1_cgrm_ms": round(o1["cgrm_ms"], 2),
        "r1_retries": o1["retries"],
    }


def main() -> None:
    out = [run_for_model(m) for m in MODELS]
    print("\nSUMMARY JSON:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
