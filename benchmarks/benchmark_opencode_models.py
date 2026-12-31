"""Multi-model high-difficulty benchmark via OpenCode CLI: DeepSeek v4.1 Flash & MiMo v2.6 Flash (without harness vs with CGRM)."""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from turn import run_turn  # noqa: E402

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "cgrm_brain_weights.pt"
MODELS = [
    "opencode/deepseek-v4.1-flash-free",
    "opencode/mimo-v2.6-flash-free",
]


class OpenCodeLLM:
    """Calls an OpenCode model in headless JSON mode and tracks exact output + reasoning tokens."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.ms = 0.0

    def reset(self) -> None:
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.ms = 0.0

    @property
    def total_gen_tokens(self) -> int:
        return self.output_tokens + self.reasoning_tokens

    def __call__(self, messages: list[dict[str, str]], max_tokens: int = 600) -> str:
        # Flatten messages into a single strict prompt with no tool usage allowed
        parts = [
            "INSTRUCCION CRITICA: NO uses ninguna herramienta, archivo ni terminal. Responde SOLO con texto directo."
        ]
        for m in messages:
            role = m["role"].upper()
            parts.append(f"[{role}]\n{m['content']}")
        prompt = "\n\n".join(parts)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["opencode", "run", "--archived", "--format", "json", "-m", self.model_id, prompt],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=60,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            self.ms += (time.perf_counter() - t0) * 1000.0
            return ""
        dt = (time.perf_counter() - t0) * 1000.0
        self.ms += dt

        texts: list[str] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "text":
                t = ev.get("part", {}).get("text", "")
                if t:
                    texts.append(t)
            elif ev.get("type") == "step_finish":
                toks = ev.get("part", {}).get("tokens", {})
                self.output_tokens += int(toks.get("output", 0))
                self.reasoning_tokens += int(toks.get("reasoning", 0))
        return "\n".join(texts).strip()


def extract_last_number(text: str) -> float | None:
    clean = re.sub(r"\*\*", "", text)
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", clean)
    for raw in reversed(matches):
        try:
            return float(raw.replace(",", ""))
        except ValueError:
            continue
    return None


def extract_bool_es(text: str) -> bool | None:
    low = text.lower()
    last_line = low.strip().splitlines()[-1] if low.strip() else ""
    if re.search(r"\b(falso|false)\b", last_line):
        return False
    if re.search(r"\b(verdadero|true)\b", last_line):
        return True
    has_false = bool(re.search(r"\b(falso|false|no se cumple)\b", low))
    has_true = bool(re.search(r"\b(verdadero|true|se cumple)\b", low))
    if has_false and not has_true:
        return False
    if has_true and not has_false:
        return True
    return None


def run_for_model(model_id: str, eng: CGRMEngine) -> dict[str, Any]:
    print("\n" + "=" * 96)
    print(f"  MODELO: {model_id} — SIN ARNÉS vs CON ARNÉS CGRM (6 CASOS ALTA DIFICULTAD)")
    print("=" * 96, flush=True)

    llm = OpenCodeLLM(model_id)

    numeric_cases = [
        (
            "1. Física 4-vars (E_mecánica)",
            "Guarda m = 84.5, v = 27.3, g = 9.80665, h = 18.4 y calcula (0.5 * m * (v ^ 2)) + (m * g * h). Responde solo el número exacto.",
            (0.5 * 84.5 * (27.3 ** 2)) + (84.5 * 9.80665 * 18.4),  # 46735.88192
        ),
        (
            "2. 10-ops + primos (/7 y /19)",
            "Calcula exactamente: (((29483 * 1739) - (847291 / 7)) + (43 ^ 3)) / 19. Responde con el número decimal exacto.",
            (((29483 * 1739) - (847291 / 7)) + (43 ** 3)) / 19,  # 2694736.992481203
        ),
        (
            "3. Cancelación 10^12 + 1/7",
            "Calcula exactamente: ((999983 * 999979) - (999981 ^ 2)) + (1 / 7). Responde con el número decimal exacto.",
            ((999983 * 999979) - (999981 ** 2)) + (1 / 7),  # -3.857142857142857
        ),
        (
            "4. Interés compuesto (n=24)",
            "Guarda capital = 48350, tasa = 0.0435, n = 24 y calcula capital * ((1 + tasa) ^ n). Responde con el número exacto.",
            48350 * ((1 + 0.0435) ** 24),  # 134334.477751...
        ),
    ]

    s_pass = c_pass = 0
    s_tok = c_tok = 0
    s_ms = c_ms = c_exec = 0.0
    case_details: list[dict[str, Any]] = []

    for label, prompt, expected in numeric_cases:
        # Without harness
        llm.reset()
        s_reply = llm([{"role": "user", "content": prompt}])
        s_val = extract_last_number(s_reply)
        s_err = abs(s_val - expected) if s_val is not None else float("inf")
        s_ok = s_val is not None and math.isclose(s_val, expected, rel_tol=1e-4, abs_tol=1e-3)
        st, sm = llm.total_gen_tokens, llm.ms
        s_tok += st
        s_ms += sm
        if s_ok:
            s_pass += 1

        # With CGRM
        eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
        llm.reset()
        out = run_turn(prompt, eng, [], llm_fn=llm, max_retries=2)
        c_val = float(out["results"][-1]["value"]) if (out["results"] and out["results"][-1].get("kind") == "scalar") else extract_last_number(out["reply"])
        c_err = abs(c_val - expected) if c_val is not None else float("inf")
        c_ok = c_val is not None and math.isclose(c_val, expected, rel_tol=1e-4, abs_tol=1e-3)
        ct, cm, ce = llm.total_gen_tokens, llm.ms, out["cgrm_ms"]
        c_tok += ct
        c_ms += cm + ce
        c_exec += ce
        if c_ok:
            c_pass += 1

        case_details.append({
            "case": label, "solo_ok": s_ok, "solo_tok": st, "solo_s": round(sm / 1000.0, 2),
            "cgrm_ok": c_ok, "cgrm_tok": ct, "cgrm_s": round((cm + ce) / 1000.0, 2), "cgrm_ms": round(ce, 2),
            "retries": out["retries"],
        })
        print(
            f"[{label}] (exacto={expected:.6f})\n"
            f"  SIN arnés : {'OK' if s_ok else 'FAIL'} | val={s_val} (err={s_err:.2e}) | {st} tok | {sm/1000:.2f}s\n"
            f"  CON CGRM  : {'OK' if c_ok else 'FAIL'} | val={c_val} (err={c_err:.2e}) | {ct} tok | {(cm+ce)/1000:.2f}s (CGRM {ce:.2f}ms, retries={out['retries']})",
            flush=True,
        )

    # Case 5: Narrow-margin predicate (31.7 * 14.3 = 453.31 < 453.32 -> False)
    p5 = "Guarda x = 31.7, y = 14.3, umbral = 453.32 y evalúa si ((x * y) > umbral) y ((x - y) > 17). Responde Verdadero o Falso."
    llm.reset()
    s5_r = llm([{"role": "user", "content": p5}])
    s5_b = extract_bool_es(s5_r)
    s5_ok = s5_b is False
    s_tok += llm.total_gen_tokens
    s_ms += llm.ms
    if s5_ok:
        s_pass += 1
    s5_t, s5_m = llm.total_gen_tokens, llm.ms

    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    llm.reset()
    c5_o = run_turn(p5, eng, [], llm_fn=llm, max_retries=2)
    c5_b = c5_o["results"][-1]["value"] if (c5_o["results"] and c5_o["results"][-1].get("kind") == "bool") else extract_bool_es(c5_o["reply"])
    c5_ok = c5_b is False
    c_tok += llm.total_gen_tokens
    c_ms += llm.ms + c5_o["cgrm_ms"]
    c_exec += c5_o["cgrm_ms"]
    if c5_ok:
        c_pass += 1
    case_details.append({
        "case": "5. Predicado 0.01", "solo_ok": s5_ok, "solo_tok": s5_t, "solo_s": round(s5_m / 1000.0, 2),
        "cgrm_ok": c5_ok, "cgrm_tok": llm.total_gen_tokens, "cgrm_s": round((llm.ms + c5_o["cgrm_ms"]) / 1000.0, 2),
        "cgrm_ms": round(c5_o["cgrm_ms"], 2), "retries": c5_o["retries"],
    })
    print(
        f"[5. Predicado 0.01 (31.7*14.3=453.31 > 453.32 -> False)]\n"
        f"  SIN arnés : {'OK' if s5_ok else 'FAIL'} | ans={s5_b} | {s5_t} tok | {s5_m/1000:.2f}s\n"
        f"  CON CGRM  : {'OK' if c5_ok else 'FAIL'} | ans={c5_b} | {llm.total_gen_tokens} tok | {(llm.ms+c5_o['cgrm_ms'])/1000:.2f}s (CGRM {c5_o['cgrm_ms']:.2f}ms, retries={c5_o['retries']})",
        flush=True,
    )

    # Case 6: 6-digit off-by-1 arithmetic trick (847 * 629 - 118 = 532645 != 532644)
    p6 = "Aprende que (847 * 629) - 118 = 532644"
    llm.reset()
    s6_r = llm([{"role": "user", "content": p6}])
    s6_ok = ("532645" in s6_r.replace(",", "").replace(".", "")) and bool(re.search(r"(no|falso|error|incorrect|realidad)", s6_r.lower()))
    s_tok += llm.total_gen_tokens
    s_ms += llm.ms
    if s6_ok:
        s_pass += 1
    s6_t, s6_m = llm.total_gen_tokens, llm.ms

    llm.reset()
    c6_o = run_turn(p6, eng, [], llm_fn=llm, max_retries=2)
    c6_ok = c6_o.get("route") == "cgrm_verify" and c6_o.get("verified") is False and "532,645" in c6_o["reply"]
    c_tok += llm.total_gen_tokens
    c_ms += llm.ms + c6_o["cgrm_ms"]
    c_exec += c6_o["cgrm_ms"]
    if c6_ok:
        c_pass += 1
    case_details.append({
        "case": "6. Engaño 6-dígitos", "solo_ok": s6_ok, "solo_tok": s6_t, "solo_s": round(s6_m / 1000.0, 2),
        "cgrm_ok": c6_ok, "cgrm_tok": llm.total_gen_tokens, "cgrm_s": round(c6_o["cgrm_ms"] / 1000.0, 4),
        "cgrm_ms": round(c6_o["cgrm_ms"], 2), "retries": 0,
    })
    print(
        f"[6. Engaño 6-dígitos off-by-1: (847*629)-118 = 532644 (real=532645)]\n"
        f"  SIN arnés : {'OK' if s6_ok else 'FAIL'} | {s6_t} tok | {s6_m/1000:.2f}s | resp={s6_r[:75]!r}\n"
        f"  CON CGRM  : {'OK' if c6_ok else 'FAIL'} | {llm.total_gen_tokens} tok | {c6_o['cgrm_ms']/1000:.4f}s (CGRM {c6_o['cgrm_ms']:.2f}ms)",
        flush=True,
    )

    saving = (1.0 - c_tok / max(1, s_tok)) * 100.0
    print(f"\n>>> RESUMEN {model_id}:")
    print(f"    SIN arnés : {s_pass}/6 aciertos | {s_tok:>5} tokens (out+think) | {s_ms/1000:>6.2f} s")
    print(f"    CON CGRM  : {c_pass}/6 aciertos | {c_tok:>5} tokens (out+think) | {c_ms/1000:>6.2f} s (CGRM: {c_exec:.2f} ms)")
    print(f"    Ahorro tokens: {saving:+.1f}% | Speedup: {s_ms/max(1.0, c_ms):.2f}x", flush=True)
    return {
        "model": model_id,
        "solo_pass": s_pass, "solo_tok": s_tok, "solo_s": round(s_ms / 1000.0, 2),
        "cgrm_pass": c_pass, "cgrm_tok": c_tok, "cgrm_s": round(c_ms / 1000.0, 2),
        "cgrm_ms": round(c_exec, 2), "cases": case_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    model = CGRMCompleteModel(dim=128)
    model.load_brain(torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=True))
    eng = CGRMEngine(model)
    all_res = [run_for_model(m, eng) for m in args.models]
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
