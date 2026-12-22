"""Benchmark & comparison suite for CGRM Coprocessor (float64 Sherman-Morrison + Clifford AST ALU)."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from cgrm.mcp_server import create_server

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "cgrm_brain_weights.pt"


def check_local_llm() -> tuple[bool, str]:
    try:
        req = urllib.request.Request("http://localhost:1337/v1/models")
        with urllib.request.urlopen(req, timeout=1.5) as r:
            data = json.loads(r.read().decode())
            models = [m.get("id", "?") for m in data.get("data", [])]
            return True, ", ".join(models) or "online"
    except Exception as exc:
        return False, f"offline ({type(exc).__name__})"


def main() -> None:
    print("=" * 72)
    print("  CGRM COPROCESSOR BENCHMARK & COMPARISON (43,954-node Spanish Vault)")
    print("=" * 72)

    llm_alive, llm_info = check_local_llm()
    print(f"Local LLM (localhost:1337): {llm_info}")

    t0 = time.perf_counter()
    _, eng = create_server(WEIGHTS_PATH)
    load_ms = (time.perf_counter() - t0) * 1000.0
    stats = eng.execute_json(json.dumps({"op": "state", "action": "stats"}))
    print(f"Checkpoint load: {load_ms:.1f} ms | vault={stats['vault_size']:,} | rotors={stats['rotors_count']} | dim={stats['dim']}\n")

    # 1. Exact float64 AST Math
    math_cases = [
        (
            "(450 * 12) + 89",
            {
                "t": "bin", "op": "add",
                "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 450}, "b": {"t": "num", "v": 12}},
                "b": {"t": "num", "v": 89},
            },
            5489.0,
        ),
        (
            "2^32 - 1",
            {
                "t": "bin", "op": "sub",
                "a": {"t": "bin", "op": "pow", "a": {"t": "num", "v": 2}, "b": {"t": "num", "v": 32}},
                "b": {"t": "num", "v": 1},
            },
            4294967295.0,
        ),
        (
            "((987654 * 321) / 3) - 1000",
            {
                "t": "bin", "op": "sub",
                "a": {
                    "t": "bin", "op": "div",
                    "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 987654}, "b": {"t": "num", "v": 321}},
                    "b": {"t": "num", "v": 3},
                },
                "b": {"t": "num", "v": 1000},
            },
            105677978.0,
        ),
    ]
    print("--- 1. EXACT FLOAT64 AST ARITHMETIC (0 CoT tokens) ---")
    for label, expr, expected in math_cases:
        r = eng.execute_json(json.dumps({"op": "eval", "expr": expr}))
        err = abs(r["value"] - expected)
        print(f"  {label:30s} = {r['value']:>16,.4f} | abs_err={err:.2e} | {r['latency_ms']:.3f} ms")

    # 2. Sherman-Morrison float64 vs Legacy W_fast float32 (20 facts)
    pairs = [
        ("agua", "vapor"), ("fuego", "ceniza"), ("hielo", "frío"),
        ("sol", "calor"), ("viento", "erosión"), ("lluvia", "inundación"),
        ("oxígeno", "combustión"), ("electricidad", "luz"), ("gravedad", "caída"),
        ("tiempo", "envejecimiento"), ("semilla", "árbol"), ("nube", "tormenta"),
        ("hambre", "debilidad"), ("música", "alegría"), ("veneno", "muerte"),
        ("estudio", "conocimiento"), ("fricción", "calor"), ("presión", "explosión"),
        ("corrosión", "óxido"), ("vacuna", "inmunidad"),
    ]
    print("\n--- 2. SHERMAN-MORRISON (float64) vs LEGACY W_fast (float32) — 20 FACTS ---")
    t_sm0 = time.perf_counter()
    for s, o in pairs:
        eng.execute_json(json.dumps({"op": "assert", "s": s, "r": "Causes", "o": o}))
    t_sm_ins = (time.perf_counter() - t_sm0) * 1000.0

    # Warm up matrix cache once, then measure warm queries
    sm_hits = 0
    sm_sims = []
    q_latencies = []
    for s, o in pairs:
        r = eng.execute_json(json.dumps({"op": "query", "s": s, "r": "Causes", "o": "?", "top_k": 1}))
        q_latencies.append(r["latency_ms"])
        rec = eng.model.recall_64(s, "Causes", top_k=1)
        target = eng.model.resolve_word(o) or o
        if rec and rec[0][0] == target:
            sm_hits += 1
            sm_sims.append(rec[0][1])

    # Legacy W_fast rank-1 delta rule on same 20 pairs
    t_leg0 = time.perf_counter()
    for s, o in pairs:
        eng.model.learn_chain_rule(s, o)
    t_leg_ins = (time.perf_counter() - t_leg0) * 1000.0

    leg_hits = 0
    leg_sims = []
    for s, o in pairs:
        u = eng.model.force_vec(s)
        pred = eng.model.W_fast @ eng.model._causal_key(u)
        target = eng.model.resolve_word(o) or o
        if pred.norm().item() > 0.5:
            w, sim = eng.model.decode_vec(pred, top_k=1)[0]
            if w == target:
                leg_hits += 1
                leg_sims.append(sim)

    avg_sm_sim = sum(sm_sims) / len(sm_sims) if sm_sims else 0.0
    avg_leg_sim = sum(leg_sims) / len(leg_sims) if leg_sims else 0.0
    warm_q = sum(q_latencies[1:]) / max(1, len(q_latencies) - 1)
    print(f"  Sherman-Morrison float64 : {sm_hits:2d}/20 exact recall (avg_cos={avg_sm_sim:.4f}) | insert_20={t_sm_ins:.2f} ms | warm_query={warm_q:.3f} ms (cold={q_latencies[0]:.2f} ms)")
    print(f"  Legacy W_fast float32    : {leg_hits:2d}/20 exact recall (avg_cos={avg_leg_sim:.4f}) | insert_20={t_leg_ins:.2f} ms")

    # 3. Contradiction blocking + Self-correction loop
    print("\n--- 3. GUARDRAILS: CONTRADICTION & SELF-CORRECTION ---")
    r_conf = eng.execute_json(json.dumps({"op": "assert", "s": "fuego", "r": "Causes", "o": "hielo"}))
    print(f"  Contradiction test : ok={r_conf['ok']} | {r_conf['error']}")

    r_hint = eng.execute_json(json.dumps({"op": "query", "s": "velocid", "r": "?", "o": "?"}))
    print(f"  Typo self-correct  : ok={r_hint['ok']} | {r_hint['error']}")

    # 4. Clifford geometry
    print("\n--- 4. CLIFFORD GEOMETRY Cl(128,0) IN FLOAT64 ---")
    for op in ("dot", "wedge", "geo"):
        r = eng.execute_json(
            json.dumps(
                {
                    "op": "eval",
                    "expr": {
                        "t": "bin",
                        "op": op,
                        "a": {"t": "var", "name": "agua"},
                        "b": {"t": "var", "name": "fuego"},
                    },
                }
            )
        )
        print(f"  {op:5s}(agua, fuego) -> {r['value']} ({r['latency_ms']:.3f} ms)")

    # 5. Clean up session state
    r_clear = eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    print(f"\nSession clear: ok={r_clear['ok']} ({r_clear['latency_ms']:.3f} ms)")


if __name__ == "__main__":
    main()
