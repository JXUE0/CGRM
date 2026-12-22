"""Head-to-head benchmark: Qwen3.5-9B solo (CoT) vs Qwen3.5-9B + CGRM Coprocessor."""
from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from pathlib import Path

from cgrm.mcp_server import create_server

LLM_URL = "http://localhost:1337/v1/chat/completions"
LLM_MODEL = "qwen3.5-9b-generic-gpu"
WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "cgrm_brain_weights.pt"

CGRM_COMPILER_PROMPT = """Eres un compilador semántico para el coprocesador CGRM.
NO hagas cálculos mentales. Traduce la instrucción del usuario a UNA lista JSON de comandos CGRM y NADA más.

Regla clave:
- Para aritmética sobre números y variables numéricas usa SIEMPRE: add, sub, mul, div, pow.
- Usa dot, wedge, geo SOLO si el usuario pide explícitamente producto geométrico/punto/cuña de vectores conceptuales.

Comandos válidos:
1) {"op":"assert","s":"<entidad>","r":"<relacion>","o":<entidad_o_numero>}
2) {"op":"query","s":"<entidad_o_?>","r":"<rel_o_?>","o":"<entidad_o_?>"}
3) {"op":"eval","expr":<AST>}
   AST:
   - {"t":"num","v":<numero>}
   - {"t":"var","name":"<nombre>"}
   - {"t":"un","op":"neg"|"not"|"abs"|"inv"|"rev","a":<AST>}
   - {"t":"bin","op":"add"|"sub"|"mul"|"div"|"pow"|"geo"|"wedge"|"dot"|"and"|"or"|"eq"|"lt"|"gt","a":<AST>,"b":<AST>}

Ejemplo con variables:
Usuario: "Guarda x = 3 y calcula x * 4"
Salida: [{"op":"assert","s":"x","r":"value","o":3},{"op":"eval","expr":{"t":"bin","op":"mul","a":{"t":"var","name":"x"},"b":{"t":"num","v":4}}}]

Devuelve SOLO el array JSON válido."""


def call_qwen(messages: list[dict], enable_thinking: bool, max_tokens: int = 1024) -> dict:
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(LLM_URL, body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.load(resp)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    choice = data["choices"][0]["message"]
    content = choice.get("content") or ""
    reasoning = choice.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    comp_tokens = usage.get("completion_tokens")
    if comp_tokens is None:
        # Rough fallback if server omits usage
        comp_tokens = max(1, (len(content) + len(reasoning)) // 4)
    return {
        "content": content,
        "reasoning": reasoning,
        "completion_tokens": comp_tokens,
        "latency_ms": dt_ms,
    }


def extract_number_from_text(text: str) -> float | None:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    # Remove thousands separators like 105,677,978 or 105 677 978
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", clean)
    if not nums:
        return None
    for raw in reversed(nums):
        try:
            return float(raw.replace(",", ""))
        except ValueError:
            continue
    return None


def parse_json_array(text: str) -> list[dict] | None:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\[.*\]", clean, flags=re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    m_obj = re.search(r"\{.*\}", clean, flags=re.S)
    if m_obj:
        try:
            obj = json.loads(m_obj.group(0))
            if isinstance(obj, dict):
                return [obj]
        except json.JSONDecodeError:
            pass
    return None


def run_benchmark() -> None:
    print("=" * 78)
    print(f"  HEAD-TO-HEAD: {LLM_MODEL} SOLO (CoT) vs {LLM_MODEL} + CGRM (float64)")
    print("=" * 78)

    _, eng = create_server(WEIGHTS_PATH)

    tasks = [
        (
            "Aritmética 1: ((987654 * 321) / 3) - 1000",
            "Calcula exactamente: ((987654 * 321) / 3) - 1000. Responde con el número final exacto.",
            105677978.0,
        ),
        (
            "Aritmética 2: (4839 * 729) + (12543 - 8765)",
            "Calcula exactamente: (4839 * 729) + (12543 - 8765). Responde con el número final exacto.",
            3531409.0,
        ),
        (
            "Potencia: (2^24) - 123456",
            "Calcula exactamente: (2 elevado a 24) - 123456. Responde con el número final exacto.",
            16653760.0,
        ),
        (
            "Variables: velocidad=9.81, tiempo=14.5 -> v*t + 12.75",
            "Guarda velocidad = 9.81 y tiempo = 14.5, y calcula (velocidad * tiempo) + 12.75. Responde con el número exacto.",
            154.995,
        ),
    ]

    solo_tokens_total = 0
    solo_ms_total = 0.0
    solo_correct = 0

    cgrm_tokens_total = 0
    cgrm_llm_ms_total = 0.0
    cgrm_exec_ms_total = 0.0
    cgrm_correct = 0

    print(f"\n{'TAREA':<46} | {'SOLO (CoT)':<24} | {'QWEN + CGRM':<28}")
    print("-" * 106)

    for name, prompt, expected in tasks:
        # --- 1. Qwen standalone (thinking enabled) ---
        solo = call_qwen(
            [
                {"role": "system", "content": "Resuelve el problema con precisión y da el resultado numérico final."},
                {"role": "user", "content": prompt},
            ],
            enable_thinking=True,
            max_tokens=256,
        )
        solo_val = extract_number_from_text(solo["content"])
        solo_ok = solo_val is not None and math.isclose(solo_val, expected, rel_tol=1e-6, abs_tol=1e-4)
        solo_tokens_total += solo["completion_tokens"]
        solo_ms_total += solo["latency_ms"]
        if solo_ok:
            solo_correct += 1

        # --- 2. Qwen + CGRM (thinking OFF -> semantic compiler -> CGRMEngine float64) ---
        eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
        messages = [
            {"role": "system", "content": CGRM_COMPILER_PROMPT},
            {"role": "user", "content": prompt},
        ]
        cgrm_val = None
        toks_used = 0
        llm_ms = 0.0
        exec_ms = 0.0

        for attempt in range(2):
            res_llm = call_qwen(messages, enable_thinking=False, max_tokens=300)
            toks_used += res_llm["completion_tokens"]
            llm_ms += res_llm["latency_ms"]
            cmds = parse_json_array(res_llm["content"])
            if not cmds:
                messages.append({"role": "assistant", "content": res_llm["content"]})
                messages.append({"role": "user", "content": "ERR_SYNTAX: Devuelve SOLO un array JSON válido de comandos CGRM."})
                continue

            had_error = None
            last_res = None
            for cmd in cmds:
                t_ex = time.perf_counter()
                last_res = eng.execute_json(json.dumps(cmd, ensure_ascii=False))
                exec_ms += (time.perf_counter() - t_ex) * 1000.0
                if not last_res.get("ok"):
                    had_error = last_res.get("error")
                    break
            if had_error:
                messages.append({"role": "assistant", "content": res_llm["content"]})
                messages.append({"role": "user", "content": f"Corrige el comando. Error CGRM: {had_error}"})
                continue
            if last_res and last_res.get("kind") == "scalar":
                cgrm_val = last_res["value"]
            break

        cgrm_ok = cgrm_val is not None and math.isclose(cgrm_val, expected, rel_tol=1e-6, abs_tol=1e-4)
        cgrm_tokens_total += toks_used
        cgrm_llm_ms_total += llm_ms
        cgrm_exec_ms_total += exec_ms
        if cgrm_ok:
            cgrm_correct += 1

        s_tag = "OK" if solo_ok else f"FAIL({solo_val})"
        c_tag = "OK" if cgrm_ok else f"FAIL({cgrm_val})"
        print(
            f"{name:<46} | {s_tag:<8} {solo['completion_tokens']:>4}t {solo['latency_ms']/1000:>5.1f}s | "
            f"{c_tag:<8} {toks_used:>4}t {llm_ms/1000:>4.1f}s (+{exec_ms:.2f}ms CGRM)",
            flush=True,
        )

    # --- 5. Contradiction & Stateful Memory test ---
    print("\n--- PRUEBA 5: MEMORIA CAUSAL + CONTRADICCIÓN (Qwen + CGRM) ---")
    eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
    r_a1 = eng.execute_json(json.dumps({"op": "assert", "s": "criptonita", "r": "Causes", "o": "debilidad"}))
    r_a2 = eng.execute_json(json.dumps({"op": "assert", "s": "criptonita", "r": "Causes", "o": "fuerza"}))
    r_q = eng.execute_json(json.dumps({"op": "query", "s": "criptonita", "r": "Causes", "o": "?", "top_k": 1}))
    print(f"  1) assert(criptonita, Causes, debilidad) -> ok={r_a1['ok']} ({r_a1['latency_ms']:.3f} ms)")
    print(f"  2) assert(criptonita, Causes, fuerza)    -> ok={r_a2['ok']} | {r_a2.get('error')}")
    print(f"  3) query(criptonita, Causes, ?)          -> {r_q['matches']}")

    print("\n" + "=" * 78)
    print("  RESUMEN GLOBAL (4 TAREAS DE CÁLCULO)")
    print("=" * 78)
    tok_saving = (1.0 - (cgrm_tokens_total / max(1, solo_tokens_total))) * 100.0
    speedup = solo_ms_total / max(1.0, cgrm_llm_ms_total + cgrm_exec_ms_total)
    print(f"  Qwen3.5-9B SOLO (CoT) : {solo_correct}/4 exactas | {solo_tokens_total:>5} tokens | {solo_ms_total/1000:>6.2f} s")
    print(f"  Qwen3.5-9B + CGRM     : {cgrm_correct}/4 exactas | {cgrm_tokens_total:>5} tokens | {(cgrm_llm_ms_total+cgrm_exec_ms_total)/1000:>6.2f} s (CGRM: {cgrm_exec_ms_total:.2f} ms)")
    print(f"  Ahorro de tokens      : {tok_saving:+.1f}% | Speedup total: {speedup:.2f}x")


if __name__ == "__main__":
    run_benchmark()
