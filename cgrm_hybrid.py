"""CGRM híbrido: Qwen local = compilador semántico + voz; CGRMEngine = álgebra float64 + memoria Sherman-Morrison."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from cgrm_engine import FLOAT64_EXACT_INT_LIMIT, CGRMEngine, scalars_equal
from cgrm_model import CGRMCompleteModel

LLM_URL = os.environ.get("CGRM_LLM_URL", "http://localhost:1337/v1/chat/completions")
LLM_MODEL = os.environ.get("CGRM_LLM_MODEL", "qwen3.5-9b-generic-gpu")
WEIGHTS_PATH = Path(__file__).resolve().parent / "cgrm_brain_weights.pt"

COMPILER_PROMPT = """Eres un compilador semántico para el coprocesador CGRM.
NO hagas cálculos mentales ni inventes hechos. Traduce la pregunta del usuario a un array JSON de comandos CGRM y NADA más.
Si es solo saludo o charla general sin cálculos ni hechos, devuelve [].

Reglas clave:
- Para aritmética sobre números y variables numéricas usa SIEMPRE: add, sub, mul, div, pow.
- Usa dot, wedge, geo SOLO para geometría entre vectores conceptuales.
- NUNCA uses assert para sobrescribir identidades matemáticas (ej. "2+2=10"); usa eval con eq para verificarlas.
- Si el usuario enseña una relación o fija una variable, usa assert.
- Si el usuario pregunta por hechos/relaciones de un concepto, usa query con 1 o 2 '?'.
- Si el usuario pide estado, entidades o limpiar memoria de sesión, usa state.

Comandos válidos:
1) {"op":"assert","s":"<entidad>","r":"<relacion>","o":<entidad_o_numero>}
2) {"op":"query","s":"<entidad_o_?>","r":"<rel_o_?>","o":"<entidad_o_?>","top_k":3}
3) {"op":"eval","expr":<AST>}
   AST:
   - {"t":"num","v":<numero>}
   - {"t":"var","name":"<nombre>"}
   - {"t":"un","op":"neg"|"not"|"abs"|"inv"|"rev","a":<AST>}
   - {"t":"bin","op":"add"|"sub"|"mul"|"div"|"pow"|"geo"|"wedge"|"dot"|"and"|"or"|"eq"|"lt"|"gt","a":<AST>,"b":<AST>}
4) {"op":"state","action":"list_entities"|"clear"|"stats"}

Ejemplo con variables:
Usuario: "Guarda x = 3 y calcula x * 4"
Salida: [{"op":"assert","s":"x","r":"value","o":3},{"op":"eval","expr":{"t":"bin","op":"mul","a":{"t":"var","name":"x"},"b":{"t":"num","v":4}}}]

Devuelve SOLO el array JSON válido."""

ANSWER_PROMPT = """Eres la voz de CGRM. Responde en español, breve y natural.
Usa SOLO los RESULTADOS de CGRM dados; si hubo un error o contradicción, explícalo claramente sin inventar datos.
Fecha/hora actual: {now}."""


def llm(messages: list[dict[str, str]], max_tokens: int = 300) -> str:
    body = json.dumps(
        {
            "model": LLM_MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(LLM_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        text = json.load(r)["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _parse_json_commands(raw: str) -> list[dict[str, Any]] | None:
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m_arr = re.search(r"\[.*\]", clean, flags=re.S)
    if m_arr:
        try:
            parsed = json.loads(m_arr.group(0))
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


def _format_scalar(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val)):,}"
    return f"{val:,.6f}".rstrip("0").rstrip(".")


def _py_ast_to_cgrm_ast(node: ast.AST) -> dict[str, Any]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return {"t": "num", "v": float(node.value)}
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return {"t": "un", "op": "neg", "a": _py_ast_to_cgrm_ast(node.operand)}
        if isinstance(node.op, ast.UAdd):
            return _py_ast_to_cgrm_ast(node.operand)
    if isinstance(node, ast.BinOp):
        op_map = {
            ast.Add: "add",
            ast.Sub: "sub",
            ast.Mult: "mul",
            ast.Div: "div",
            ast.Pow: "pow",
        }
        op_name = op_map.get(type(node.op))
        if op_name is not None:
            return {
                "t": "bin",
                "op": op_name,
                "a": _py_ast_to_cgrm_ast(node.left),
                "b": _py_ast_to_cgrm_ast(node.right),
            }
    raise ValueError("Unsupported arithmetic node")


# Words that may surround a bare arithmetic claim. Anything else (e.g. "si ..., calcula ...") means the
# claim is only part of a larger request, which must go through the compiler instead of the shortcut.
_CLAIM_FILLER_WORDS = {
    "aprende", "aprender", "apréndete", "recuerda", "memoriza", "guarda", "que", "verifica", "comprueba",
    "confirma", "es", "cierto", "verdad", "learn", "remember", "that", "verify", "check", "confirm", "is", "true",
}


def _claim_is_whole_request(question: str, match: re.Match[str]) -> bool:
    rest = question[: match.start()] + " " + question[match.end():]
    words = re.findall(r"[^\W\d_]+", rest.lower())
    return all(w in _CLAIM_FILLER_WORDS for w in words)


def _is_beyond_exact_int_range(val: float) -> bool:
    return float(val).is_integer() and abs(val) >= FLOAT64_EXACT_INT_LIMIT


def _requested_decimals(question: str) -> int | None:
    """Return the number of decimals the user asked for ('redondea a 4 decimales'), if any."""
    low = question.lower()
    m = re.search(r"(\d+)\s*(?:cifras\s+)?(?:decimales|decimal|decimal places)", low)
    if m:
        return int(m.group(1))
    if re.search(r"sin decimales|al entero|a entero|nearest integer|whole number", low):
        return 0
    return None


def _verify_math_claim(question: str, engine: CGRMEngine) -> dict[str, Any] | None:
    """Detect pure numeric equality claims (e.g. 'aprende que 2+2=10') and verify them in float64."""
    m = re.search(
        r"(?<![a-zA-Z_])([\d\.\(\)\s]+[\+\-\*\/\^][\d\.\(\)\s\+\-\*\/\^]*)\s*=\s*(-?[\d\.\(\)\s\+\-\*\/\^]+)(?![a-zA-Z_])",
        question,
    )
    if not m or not _claim_is_whole_request(question, m):
        return None
    lhs_raw = m.group(1).strip()
    rhs_raw = m.group(2).strip()
    try:
        t0 = time.perf_counter()
        lhs_ast = _py_ast_to_cgrm_ast(ast.parse(lhs_raw.replace("^", "**"), mode="eval").body)
        rhs_ast = _py_ast_to_cgrm_ast(ast.parse(rhs_raw.replace("^", "**"), mode="eval").body)
        r_lhs = engine.execute_json(json.dumps({"op": "eval", "expr": lhs_ast}))
        r_rhs = engine.execute_json(json.dumps({"op": "eval", "expr": rhs_ast}))
        if not (r_lhs.get("ok") and r_rhs.get("ok") and r_lhs.get("kind") == "scalar" and r_rhs.get("kind") == "scalar"):
            return None
        lhs_val, rhs_val = float(r_lhs["value"]), float(r_rhs["value"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        verified: bool | None
        if _is_beyond_exact_int_range(lhs_val) or _is_beyond_exact_int_range(rhs_val):
            verified = None
            reply = (
                f"Verificación matemática (float64): NO CONCLUYENTE. {lhs_raw} ≈ {_format_scalar(lhs_val)} supera 2^53, "
                f"el límite de enteros exactos en float64, así que no puedo confirmar ni rechazar la igualdad."
            )
        elif (verified := scalars_equal(lhs_val, rhs_val)):
            reply = f"Verificación matemática (float64): VERDADERO. {lhs_raw} = {_format_scalar(lhs_val)}."
        else:
            reply = (
                f"Verificación matemática (float64): FALSO. {lhs_raw} = {_format_scalar(lhs_val)}, "
                f"no {_format_scalar(rhs_val)}. No puedo aprender una contradicción aritmética."
            )
        return {
            "route": "cgrm_verify",
            "verified": verified,
            "reply": reply,
            "commands": [{"op": "eval", "expr": lhs_ast}, {"op": "eval", "expr": rhs_ast}],
            "results": [r_lhs, r_rhs],
            "retries": 0,
            "cgrm_ms": round(dt_ms, 3),
            "total_ms": round(dt_ms, 3),
        }
    except Exception:
        return None


def run_turn(
    question: str,
    engine: CGRMEngine,
    history: list[dict[str, str]],
    llm_fn: Callable[[list[dict[str, str]], int], str] = llm,
    max_retries: int = 2,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Deterministic guardrail: never let a prompt overwrite arithmetic identities (e.g. "aprende que 2+2=10")
    math_check = _verify_math_claim(question, engine)
    if math_check is not None:
        return math_check

    compiler_msgs: list[dict[str, str]] = [
        {"role": "system", "content": COMPILER_PROMPT},
        *history[-4:],
        {"role": "user", "content": question},
    ]

    results: list[dict[str, Any]] = []
    cmds: list[dict[str, Any]] = []
    retries = 0
    cgrm_ms = 0.0

    for attempt in range(max_retries + 1):
        raw = llm_fn(compiler_msgs, 600)
        parsed = _parse_json_commands(raw)
        if parsed is None:
            if attempt < max_retries:
                retries += 1
                compiler_msgs.append({"role": "assistant", "content": raw})
                compiler_msgs.append(
                    {"role": "user", "content": "ERR_SYNTAX: Devuelve SOLO un array JSON válido de comandos CGRM o []."}
                )
                continue
            cmds = []
            break

        cmds = parsed
        if not cmds:
            break

        results = []
        retry_err: str | None = None
        for cmd in cmds:
            t_ex = time.perf_counter()
            res = engine.execute_json(json.dumps(cmd, ensure_ascii=False))
            cgrm_ms += (time.perf_counter() - t_ex) * 1000.0
            results.append(res)
            if not res.get("ok"):
                # Contradictions are real domain stops, never retry to bypass them
                if res.get("code") == "ERR_CONTRADICTION":
                    retry_err = None
                    break
                retry_err = res.get("error", "ERR_DOMAIN")
                break

        if retry_err and attempt < max_retries:
            retries += 1
            compiler_msgs.append({"role": "assistant", "content": raw})
            compiler_msgs.append(
                {
                    "role": "user",
                    "content": f"Corrige el comando y devuelve el array JSON corregido. Error CGRM: {retry_err}",
                }
            )
            continue
        break

    # Pure chat
    if not cmds:
        sys_msg = ANSWER_PROMPT.format(now=datetime.now().strftime("%Y-%m-%d %H:%M"))
        reply = llm_fn([{"role": "system", "content": sys_msg}, *history[-6:], {"role": "user", "content": question}], 250)
        return {
            "route": "chat",
            "reply": reply,
            "commands": [],
            "results": [],
            "retries": retries,
            "cgrm_ms": round(cgrm_ms, 3),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Direct exact scalar/bool eval: skip LLM verbalization so numbers are never distorted
    last = results[-1] if results else {}
    last_op = cmds[-1].get("op") if cmds else None
    if last_op == "eval" and all(r.get("ok") for r in results) and last.get("kind") in ("scalar", "bool"):
        val = last["value"]
        label = "Resultado exacto (float64)"
        if last["kind"] == "scalar":
            decimals = _requested_decimals(question)
            if decimals is not None:
                formatted = f"{round(val, decimals):,.{decimals}f}"
                label = f"Resultado (float64, redondeado a {decimals} decimales)"
            else:
                formatted = _format_scalar(val)
            if _is_beyond_exact_int_range(val):
                label = "Resultado aproximado (float64, por encima de 2^53 no todos los enteros son representables)"
        else:
            formatted = "Verdadero" if val else "Falso"
        return {
            "route": "cgrm_eval",
            "reply": f"{label}: {formatted}",
            "commands": cmds,
            "results": results,
            "retries": retries,
            "cgrm_ms": round(cgrm_ms, 3),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Verbalize structured CGRM results (assert / query / state / contradiction)
    sys_msg = ANSWER_PROMPT.format(now=datetime.now().strftime("%Y-%m-%d %H:%M"))
    facts_json = json.dumps(results, ensure_ascii=False)
    reply = llm_fn(
        [
            {"role": "system", "content": sys_msg},
            *history[-4:],
            {"role": "user", "content": f"{question}\n\nRESULTADOS CGRM:\n{facts_json}"},
        ],
        250,
    )
    return {
        "route": "cgrm",
        "reply": reply,
        "commands": cmds,
        "results": results,
        "retries": retries,
        "cgrm_ms": round(cgrm_ms, 3),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main() -> None:
    model = CGRMCompleteModel(dim=128)
    if WEIGHTS_PATH.exists():
        model.load_brain(torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=True))
    engine = CGRMEngine(model)
    history: list[dict[str, str]] = []

    print(f"CGRM híbrido listo ({LLM_MODEL} + {len(model.vault):,} conceptos en Cl({model.dim},0)).")
    print("Comandos locales: 'salir' para terminar, 'guardar' para persistir estado.\n")

    while True:
        try:
            q = input("Tú > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("salir", "exit", "quit"):
            break
        if q.lower() == "guardar":
            model.save_brain(str(WEIGHTS_PATH))
            print("CGRM > Estado guardado en cgrm_brain_weights.pt.\n")
            continue

        out = run_turn(q, engine, history)
        print(
            f"CGRM > {out['reply']}\n"
            f"  [ruta={out['route']} | retries={out['retries']} | cgrm={out['cgrm_ms']:.2f} ms | total={out['total_ms']:.0f} ms]\n"
        )
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": out["reply"]}]


if __name__ == "__main__":
    main()
