"""OpenCode Mini-SHA-256 (1 round & 2 rounds) WITH CGRM u32 bitwise operators + eval(bind=...)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from benchmarks.benchmark_opencode_hard import OpenCodeLLM, _bit_errors, _extract_hex_word, mini_sha256_rounds
from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from turn import run_turn  # noqa: E402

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


def _find_bound_hex(results: list[dict[str, Any]], var_name: str) -> str | None:
    for r in reversed(results):
        if isinstance(r, dict) and r.get("bound") == var_name and "hex" in r:
            return r["hex"][2:]
    return None


def run_for_model(model_id: str) -> dict[str, Any]:
    print(f"\n{'='*86}\nMODEL (WITH CGRM u32 + eval bind): {model_id}\n{'='*86}", flush=True)
    llm = OpenCodeLLM(model_id, timeout=90)
    eng = CGRMEngine(CGRMCompleteModel(dim=32))

    # --- Round 1 ---
    t1 = mini_sha256_rounds(1)
    _seed_regs(eng)
    p1 = (
        "Las variables a, b, c, d, e, f, g, h, k0 y w0 ya están guardadas en CGRM con el estado inicial SHA-256.\n"
        "USA eval con \"bind\" para guardar cada paso intermedio (s1, ch, t1, s0, maj, t2, a1, e1) en comandos cortos y planos:\n"
        "- s1 = rotr32(e,6) ^ rotr32(e,11) ^ rotr32(e,25)\n"
        "- ch = (e & f) ^ (bit_not(e) & g)\n"
        "- t1 = add_mod32(add_mod32(add_mod32(add_mod32(h, s1), ch), k0), w0)\n"
        "- s0 = rotr32(a,2) ^ rotr32(a,13) ^ rotr32(a,22)\n"
        "- maj = (a & b) ^ (a & c) ^ (b & c)\n"
        "- t2 = add_mod32(s0, maj)\n"
        "- a1 = add_mod32(t1, t2)  y  e1 = add_mod32(d, t1)\n"
        "Termina con: a1=0xXXXXXXXX y e1=0xXXXXXXXX."
    )
    llm.reset()
    o1 = run_turn(p1, eng, [], llm_fn=llm, max_retries=2)
    a1_hex = _find_bound_hex(o1["results"], "a1") or _extract_hex_word(o1["reply"], "a1")
    e1_hex = _find_bound_hex(o1["results"], "e1") or _extract_hex_word(o1["reply"], "e1")
    r1_err = _bit_errors(a1_hex, t1["a"]) + _bit_errors(e1_hex, t1["e"])
    r1_ok = r1_err == 0
    r1_tok, r1_s, r1_cgrm, r1_ret = llm.total_gen_tokens, round((llm.ms + o1["cgrm_ms"]) / 1000.0, 2), round(o1["cgrm_ms"], 2), o1["retries"]
    print(
        f"[B1. Mini-SHA-256 (1 round) + CGRM bind] (exact a1=0x{t1['a']:08x}, e1=0x{t1['e']:08x})\n"
        f"  CGRM : {'OK' if r1_ok else 'FAIL'} | a1=0x{a1_hex}, e1=0x{e1_hex} (bit_err={r1_err}/64) | "
        f"{r1_tok} tok | {r1_s:.2f}s (CGRM {r1_cgrm:.2f}ms, retries={r1_ret})",
        flush=True,
    )

    # --- Round 2 (builds directly on bound a1, e1 + shifted state from Round 1!) ---
    t2 = mini_sha256_rounds(2)
    if not r1_ok:
        _seed_regs(eng)
        eng.execute_json(json.dumps({"op": "assert", "s": "a1", "r": "value", "o": t1["a"]}))
        eng.execute_json(json.dumps({"op": "assert", "s": "e1", "r": "value", "o": t1["e"]}))

    p2 = (
        "Ahora calcula la Ronda 1 (segunda ronda) de SHA-256 usando las variables ya en memoria de CGRM.\n"
        "Tras la Ronda 0, los registros son: a=a1, b=a, c=b, d=c, e=e1, f=e, g=f, h=g, y usa k1 y w1.\n"
        "USA eval con \"bind\" en pasos cortos (s1_r2, ch_r2, t1_r2, s0_r2, maj_r2, t2_r2, a2, e2) para calcular a2 y e2.\n"
        "Termina con: a2=0xXXXXXXXX y e2=0xXXXXXXXX."
    )
    llm.reset()
    o2 = run_turn(p2, eng, [], llm_fn=llm, max_retries=2)
    a2_hex = _find_bound_hex(o2["results"], "a2") or _extract_hex_word(o2["reply"], "a2")
    e2_hex = _find_bound_hex(o2["results"], "e2") or _extract_hex_word(o2["reply"], "e2")
    r2_err = _bit_errors(a2_hex, t2["a"]) + _bit_errors(e2_hex, t2["e"])
    r2_ok = r2_err == 0
    r2_tok, r2_s, r2_cgrm, r2_ret = llm.total_gen_tokens, round((llm.ms + o2["cgrm_ms"]) / 1000.0, 2), round(o2["cgrm_ms"], 2), o2["retries"]
    print(
        f"[B2. Mini-SHA-256 (2 rounds) + CGRM bind] (exact a2=0x{t2['a']:08x}, e2=0x{t2['e']:08x})\n"
        f"  CGRM : {'OK' if r2_ok else 'FAIL'} | a2=0x{a2_hex}, e2=0x{e2_hex} (bit_err={r2_err}/64) | "
        f"{r2_tok} tok | {r2_s:.2f}s (CGRM {r2_cgrm:.2f}ms, retries={r2_ret})",
        flush=True,
    )

    return {
        "model": model_id,
        "round1": {"ok": r1_ok, "bit_err": r1_err, "tok": r1_tok, "s": r1_s, "cgrm_ms": r1_cgrm, "retries": r1_ret},
        "round2": {"ok": r2_ok, "bit_err": r2_err, "tok": r2_tok, "s": r2_s, "cgrm_ms": r2_cgrm, "retries": r2_ret},
    }


def main() -> None:
    out = [run_for_model(m) for m in MODELS]
    print("\nSUMMARY JSON:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
