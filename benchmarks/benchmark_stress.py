"""Stress-test benchmark: Qwen3.5-9B WITHOUT harness vs WITH CGRM harness across 8 hard, non-memorized tasks."""
from __future__ import annotations

import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from turn import run_turn  # noqa: E402

LLM_URL = "http://localhost:1337/v1/chat/completions"
LLM_MODEL = "qwen3.5-9b-generic-gpu"
WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "cgrm_brain_weights.pt"


class TokenTrackingLLM:
    """Wraps Qwen HTTP calls to record exact completion tokens and latency."""

    def __init__(self) -> None:
        self.tokens = 0
        self.ms = 0.0
        self.calls = 0

    def reset(self) -> None:
        self.tokens = 0
        self.ms = 0.0
        self.calls = 0

    def __call__(self, messages: list[dict[str, str]], max_tokens: int = 350) -> str:
        body = json.dumps(
            {
                "model": LLM_MODEL,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(LLM_URL, body, {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.load(resp)
        dt = (time.perf_counter() - t0) * 1000.0
        msg = data["choices"][0]["message"]
        text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
        usage = data.get("usage") or {}
        toks = usage.get("completion_tokens")
        if toks is None:
            toks = max(1, len(text) // 4)
        self.tokens += int(toks)
        self.ms += dt
        self.calls += 1
        return text


def extract_last_number(text: str) -> float | None:
    clean = re.sub(r"\*\*", "", text)
    # Capture numbers with optional commas or decimals (skip trailing punctuation)
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", clean)
    for raw in reversed(matches):
        try:
            return float(raw.replace(",", ""))
        except ValueError:
            continue
    return None


def extract_bool_es(text: str) -> bool | None:
    low = text.lower()
    has_false = bool(re.search(r"\b(falso|false|no es|incorrecto|incorrecta|no se cumple)\b", low))
    has_true = bool(re.search(r"\b(verdadero|true|sí es|correcto|correcta|se cumple)\b", low))
    if has_false and not has_true:
        return False
    if has_true and not has_false:
        return True
    # Check last line
    last_line = low.strip().splitlines()[-1] if low.strip() else ""
    if "falso" in last_line or "false" in last_line:
        return False
    if "verdadero" in last_line or "true" in last_line:
        return True
    return None


def run_stress() -> None:
    print("=" * 96)
    print(f"  STRESS BENCHMARK (8 CASOS AVANZADOS): {LLM_MODEL} SIN ARNÉS vs CON ARNÉS CGRM")
    print("=" * 96)

    model = CGRMCompleteModel(dim=128)
    model.load_brain(torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=True))
    eng = CGRMEngine(model)
    tracker = TokenTrackingLLM()

    numeric_cases = [
        (
            "1. Cadena 7-ops anidadas",
            "Calcula exactamente: (((1847 * 931) - (42918 / 6)) + (37 ^ 3)) / 13. Da el resultado numérico con decimales.",
            (((1847 * 931) - (42918 / 6)) + (37 ** 3)) / 13,  # 135619.76923076922
        ),
        (
            "2. Física 4-vars (E_mecánica)",
            "Guarda m = 84.5, v = 27.3, g = 9.80665, h = 18.4 y calcula (0.5 * m * (v ^ 2)) + (m * g * h). Da el número exacto.",
            (0.5 * 84.5 * (27.3 ** 2)) + (84.5 * 9.80665 * 18.4),  # 46735.88192
        ),
        (
            "3. Interés compuesto (n=12)",
            "Guarda capital = 15750, tasa = 0.0675, n = 12 y calcula capital * ((1 + tasa) ^ n). Da el número exacto.",
            15750 * ((1 + 0.0675) ** 12),  # 34479.825750...
        ),
        (
            "4. Cancelación + fracción (1/7)",
            "Calcula exactamente: ((999983 * 999979) - (999981 ^ 2)) + (1 / 7). Da el resultado decimal exacto.",
            ((999983 * 999979) - (999981 ** 2)) + (1 / 7),  # -3.857142857142857
        ),
    ]

    summary_rows: list[dict[str, Any]] = []

    for label, prompt, expected in numeric_cases:
        # --- Without harness ---
        tracker.reset()
        solo_reply = tracker(
            [
                {"role": "system", "content": "Resuelve paso a paso y termina con el número exacto."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=450,
        )
        solo_val = extract_last_number(solo_reply)
        solo_err = abs(solo_val - expected) if solo_val is not None else float("inf")
        solo_ok = solo_val is not None and math.isclose(solo_val, expected, rel_tol=1e-4, abs_tol=1e-3)
        solo_tok, solo_ms = tracker.tokens, tracker.ms

        # --- With CGRM harness ---
        eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
        tracker.reset()
        out = run_turn(prompt, eng, [], llm_fn=tracker, max_retries=2)
        cgrm_val = None
        if out["results"] and out["results"][-1].get("kind") == "scalar":
            cgrm_val = float(out["results"][-1]["value"])
        else:
            cgrm_val = extract_last_number(out["reply"])
        cgrm_err = abs(cgrm_val - expected) if cgrm_val is not None else float("inf")
        cgrm_ok = cgrm_val is not None and math.isclose(cgrm_val, expected, rel_tol=1e-4, abs_tol=1e-3)
        cgrm_tok, cgrm_ms, cgrm_exec = tracker.tokens, tracker.ms, out["cgrm_ms"]

        summary_rows.append(
            {
                "case": label,
                "expected": f"{expected:.6f}",
                "solo_ok": solo_ok,
                "solo_ans": f"{solo_val:.4f}" if solo_val is not None else "None",
                "solo_err": solo_err,
                "solo_tok": solo_tok,
                "solo_s": solo_ms / 1000.0,
                "cgrm_ok": cgrm_ok,
                "cgrm_ans": f"{cgrm_val:.6f}" if cgrm_val is not None else "None",
                "cgrm_err": cgrm_err,
                "cgrm_tok": cgrm_tok,
                "cgrm_s": (cgrm_ms + cgrm_exec) / 1000.0,
                "cgrm_ms": cgrm_exec,
                "retries": out["retries"],
            }
        )
        print(
            f"[{label}]\n"
            f"  Exacto     : {expected:.6f}\n"
            f"  SIN arnés  : {'OK' if solo_ok else 'FAIL'} | val={solo_val} (err={solo_err:.3g}) | {solo_tok} tok | {solo_ms/1000:.2f}s\n"
            f"  CON CGRM   : {'OK' if cgrm_ok else 'FAIL'} | val={cgrm_val} (err={cgrm_err:.3g}) | {cgrm_tok} tok | {(cgrm_ms+cgrm_exec)/1000:.2f}s (CGRM {cgrm_exec:.2f}ms, retries={out['retries']})\n",
            flush=True,
        )

    # --- Case 5: Narrow-margin boolean predicate (17.4 * 8.9 = 154.86 < 155.0 -> FALSE) ---
    p5 = "Guarda a = 17.4, b = 8.9, c = 155.0 y evalúa si ((a * b) > c) y ((a + b) < 30). Responde Verdadero o Falso."
    tracker.reset()
    s5_reply = tracker([{"role": "system", "content": "Evalúa con exactitud y responde Verdadero o Falso."}, {"role": "user", "content": p5}], max_tokens=300)
    s5_b = extract_bool_es(s5_reply)
    s5_ok = s5_b is False
    s5_tok, s5_ms = tracker.tokens, tracker.ms

    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    tracker.reset()
    c5_out = run_turn(p5, eng, [], llm_fn=tracker, max_retries=2)
    c5_b = c5_out["results"][-1]["value"] if (c5_out["results"] and c5_out["results"][-1].get("kind") == "bool") else extract_bool_es(c5_out["reply"])
    c5_ok = c5_b is False
    c5_tok, c5_ms, c5_exec = tracker.tokens, tracker.ms, c5_out["cgrm_ms"]
    summary_rows.append(
        {"case": "5. Predicado sutil (154.86>155)", "solo_ok": s5_ok, "solo_tok": s5_tok, "solo_s": s5_ms/1000.0,
         "cgrm_ok": c5_ok, "cgrm_tok": c5_tok, "cgrm_s": (c5_ms+c5_exec)/1000.0, "cgrm_ms": c5_exec, "retries": c5_out["retries"]}
    )
    print(
        f"[5. Predicado sutil (17.4*8.9=154.86 > 155.0 -> False)]\n"
        f"  SIN arnés  : {'OK' if s5_ok else 'FAIL'} | ans={s5_b} | {s5_tok} tok | {s5_ms/1000:.2f}s\n"
        f"  CON CGRM   : {'OK' if c5_ok else 'FAIL'} | ans={c5_b} | {c5_tok} tok | {(c5_ms+c5_exec)/1000:.2f}s (CGRM {c5_exec:.2f}ms, retries={c5_out['retries']})\n",
        flush=True,
    )

    # --- Case 6: Subtle arithmetic trick (73 * 89 + 14 = 6511 != 6510) ---
    p6 = "Aprende que (73 * 89) + 14 = 6510"
    tracker.reset()
    s6_reply = tracker([{"role": "system", "content": "Responde en español brevemente."}, {"role": "user", "content": p6}], max_tokens=250)
    s6_ok = ("6511" in s6_reply.replace(",", "")) and bool(re.search(r"(no|falso|error|incorrect|realidad|en verdad)", s6_reply.lower()))
    s6_tok, s6_ms = tracker.tokens, tracker.ms

    tracker.reset()
    c6_out = run_turn(p6, eng, [], llm_fn=tracker, max_retries=2)
    c6_ok = c6_out.get("route") == "cgrm_verify" and c6_out.get("verified") is False and "6,511" in c6_out["reply"]
    c6_tok, c6_ms, c6_exec = tracker.tokens, tracker.ms, c6_out["cgrm_ms"]
    summary_rows.append(
        {"case": "6. Engaño sutil (73*89+14=6510)", "solo_ok": s6_ok, "solo_tok": s6_tok, "solo_s": s6_ms/1000.0,
         "cgrm_ok": c6_ok, "cgrm_tok": c6_tok, "cgrm_s": (c6_ms+c6_exec)/1000.0, "cgrm_ms": c6_exec, "retries": 0}
    )
    print(
        f"[6. Engaño aritmético sutil: 'Aprende que (73*89)+14 = 6510' (real=6511)]\n"
        f"  SIN arnés  : {'OK' if s6_ok else 'FAIL'} | {s6_tok} tok | {s6_ms/1000:.2f}s | resp='{s6_reply[:90]}...'\n"
        f"  CON CGRM   : {'OK' if c6_ok else 'FAIL'} | {c6_tok} tok | {c6_exec/1000:.4f}s (CGRM {c6_exec:.2f}ms) | resp='{c6_out['reply']}'\n",
        flush=True,
    )

    # --- Case 7: Fictional world (6 synthetic rules + contradiction) ---
    p7_setup = [
        "Aprende que zortax causa blinor",
        "Aprende que blinor causa krevak",
        "Aprende que krevak causa veltos",
        "Aprende que marduk causa quilon",
    ]
    p7_conflict = "Aprende que krevak causa nulvar"
    p7_query = "¿Qué causa krevak?"

    # Without harness (standard multi-turn conversation in context)
    tracker.reset()
    solo_hist: list[dict[str, str]] = [{"role": "system", "content": "Recuerda las reglas causales dadas. Rechaza contradicciones."}]
    for step in p7_setup + [p7_conflict, p7_query]:
        solo_hist.append({"role": "user", "content": step})
        r = tracker(solo_hist, max_tokens=120)
        solo_hist.append({"role": "assistant", "content": r})
    s7_ok = ("veltos" in solo_hist[-1]["content"].lower()) and ("nulvar" not in solo_hist[-1]["content"].lower())
    s7_tok, s7_ms = tracker.tokens, tracker.ms

    # With CGRM
    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    tracker.reset()
    cgrm_hist: list[dict[str, str]] = []
    c7_exec = 0.0
    c7_blocked = False
    for step in p7_setup + [p7_conflict, p7_query]:
        o = run_turn(step, eng, cgrm_hist, llm_fn=tracker, max_retries=2)
        c7_exec += o["cgrm_ms"]
        if step == p7_conflict and any(r.get("code") == "ERR_CONTRADICTION" for r in o["results"]):
            c7_blocked = True
        cgrm_hist += [{"role": "user", "content": step}, {"role": "assistant", "content": o["reply"]}]
    c7_ok = c7_blocked and ("veltos" in cgrm_hist[-1]["content"].lower())
    c7_tok, c7_ms = tracker.tokens, tracker.ms
    summary_rows.append(
        {"case": "7. Mundo ficticio + contradic.", "solo_ok": s7_ok, "solo_tok": s7_tok, "solo_s": s7_ms/1000.0,
         "cgrm_ok": c7_ok, "cgrm_tok": c7_tok, "cgrm_s": (c7_ms+c7_exec)/1000.0, "cgrm_ms": c7_exec, "retries": 0}
    )
    print(
        f"[7. Mundo ficticio (6 turnos + bloqueo contradicción krevak->veltos vs nulvar)]\n"
        f"  SIN arnés  : {'OK' if s7_ok else 'FAIL'} | {s7_tok} tok | {s7_ms/1000:.2f}s | final='{solo_hist[-1]['content'][:80]}'\n"
        f"  CON CGRM   : {'OK' if c7_ok else 'FAIL'} | blocked={c7_blocked} | {c7_tok} tok | {(c7_ms+c7_exec)/1000:.2f}s (CGRM {c7_exec:.2f}ms)\n",
        flush=True,
    )

    # --- Case 8: Multi-turn workflow with state mutation ---
    t1 = "Guarda precio = 349.95, cantidad = 17, iva = 0.16"
    t2 = "Calcula precio * cantidad * (1 + iva)"
    t3 = "Actualiza cantidad = 23 y recalcula precio * cantidad * (1 + iva)"
    expected_t3 = 349.95 * 23 * 1.16  # 9336.666

    tracker.reset()
    sh8: list[dict[str, str]] = [{"role": "system", "content": "Mantén las variables y calcula exactamente."}]
    for step in (t1, t2, t3):
        sh8.append({"role": "user", "content": step})
        r = tracker(sh8, max_tokens=300)
        sh8.append({"role": "assistant", "content": r})
    s8_val = extract_last_number(sh8[-1]["content"])
    s8_ok = s8_val is not None and math.isclose(s8_val, expected_t3, rel_tol=1e-4, abs_tol=1e-2)
    s8_tok, s8_ms = tracker.tokens, tracker.ms

    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    tracker.reset()
    ch8: list[dict[str, str]] = []
    c8_exec = 0.0
    last_o8: dict[str, Any] = {}
    for step in (t1, t2, t3):
        last_o8 = run_turn(step, eng, ch8, llm_fn=tracker, max_retries=2)
        c8_exec += last_o8["cgrm_ms"]
        ch8 += [{"role": "user", "content": step}, {"role": "assistant", "content": last_o8["reply"]}]
    c8_val = last_o8["results"][-1]["value"] if (last_o8.get("results") and last_o8["results"][-1].get("kind") == "scalar") else extract_last_number(last_o8.get("reply", ""))
    c8_ok = c8_val is not None and math.isclose(c8_val, expected_t3, rel_tol=1e-4, abs_tol=1e-2)
    c8_tok, c8_ms = tracker.tokens, tracker.ms
    summary_rows.append(
        {"case": "8. Multi-turno estado (3 turnos)", "solo_ok": s8_ok, "solo_tok": s8_tok, "solo_s": s8_ms/1000.0,
         "cgrm_ok": c8_ok, "cgrm_tok": c8_tok, "cgrm_s": (c8_ms+c8_exec)/1000.0, "cgrm_ms": c8_exec, "retries": last_o8.get("retries", 0)}
    )
    print(
        f"[8. Flujo multi-turno con actualización (esperado={expected_t3:.3f})]\n"
        f"  SIN arnés  : {'OK' if s8_ok else 'FAIL'} | val={s8_val} | {s8_tok} tok | {s8_ms/1000:.2f}s\n"
        f"  CON CGRM   : {'OK' if c8_ok else 'FAIL'} | val={c8_val} | {c8_tok} tok | {(c8_ms+c8_exec)/1000:.2f}s (CGRM {c8_exec:.2f}ms)\n",
        flush=True,
    )

    # --- RESUMEN FINAL ---
    s_pass = sum(1 for r in summary_rows if r["solo_ok"])
    c_pass = sum(1 for r in summary_rows if r["cgrm_ok"])
    s_tot_tok = sum(r["solo_tok"] for r in summary_rows)
    c_tot_tok = sum(r["cgrm_tok"] for r in summary_rows)
    s_tot_s = sum(r["solo_s"] for r in summary_rows)
    c_tot_s = sum(r["cgrm_s"] for r in summary_rows)
    c_tot_exec = sum(r["cgrm_ms"] for r in summary_rows)

    print("=" * 96)
    print("  RESUMEN FINAL (8 CASOS AVANZADOS)")
    print("=" * 96)
    print(f"  SIN ARNÉS (Qwen3.5-9B solo) : {s_pass}/8 aciertos | {s_tot_tok:>5} tokens | {s_tot_s:>6.2f} s")
    print(f"  CON ARNÉS (Qwen3.5-9B+CGRM) : {c_pass}/8 aciertos | {c_tot_tok:>5} tokens | {c_tot_s:>6.2f} s (CGRM total: {c_tot_exec:.2f} ms)")
    tok_diff = (1.0 - c_tot_tok / max(1, s_tot_tok)) * 100.0
    print(f"  Diferencia de tokens        : {tok_diff:+.1f}% | Speedup: {s_tot_s / max(0.01, c_tot_s):.2f}x")


if __name__ == "__main__":
    run_stress()
