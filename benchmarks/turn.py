"""One question answered by a model with CGRM: it writes commands, the engine runs them, and it may correct them.

Only the benchmarks use it. Its words must not change between runs that are compared.
"""
from __future__ import annotations

import ast
import json
import math
import re
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from cgrm.engine import CGRMEngine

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
   (Si es una variable numérica con incertidumbre/error ±δ, añade "err":<numero_no_negativo> y CGRM propagará derivadas y error RSS exacto en Cl(0,0,1))
   (Si tiene unidad, añade "unit":"cm", "kg", "m/s^2", etc. "degC" y "K" son temperaturas absolutas; para un cambio de temperatura usa "delta_degC" o "delta_K")
   (Los nombres distinguen mayúsculas: M y m son dos variables. Escribe cada nombre exactamente como lo declaraste)
2) {"op":"query","s":"<entidad_o_?>","r":"<rel_o_?>","o":"<entidad_o_?>","top_k":3}
3) {"op":"eval","code":"<DSL compacto>","repeat":1}  <-- PREFERIDO para fórmulas largas o iterativas (10x menos tokens!)
   Sintaxis DSL segura:
   - Sentencias separadas por ';' con asignaciones (var = expr), literales hex (0x6a09e667) e índices k[i] (con índice de bucle i=0..repeat-1).
   - Operadores: ** (potencia), *, /, +, -, &, ^ (bit_xor), | (bit_or), ~ (bit_not), ==, <, >, and, or, not.
   - Funciones: sqrt, exp, log (natural), log10, sin, cos, tan, asin, acos, atan, atan2(y,x), sinh, cosh, tanh, gamma, erf, abs, min, max (ángulos en radianes), inv, rev, rotr32(x,n), add_mod32(a,b,c,...) (variádica), bit_xor/bit_and/bit_or, dot, wedge, geo.
   - Datos: en assert, "o" puede ser una lista de hasta 512 números con la misma unidad ("err": un número o uno por valor).
     mean(x), median(x), stdev(x) (muestra), pstdev(x) (población), sem(x), sum(x*y), len(x).
     f = fit_line(x, y) crea f_slope y f_intercept; f = fit_poly(x, y, 2) crea f_c0, f_c1, f_c2;
     f = fit_curve(y, A*exp(-k*x), A=1, k=0.1) necesita valores iniciales y crea f_A y f_k.
     Pruebas con valor p: t_test(a, b), t_test(a, media), t_test_paired(a, b), chi2_test(observados, esperados), anova(a, b, c).
   - Opcional: "repeat": N (1..1024) para bucles deterministas en O(1) tokens; "trace": true.
   (También se acepta el formato AST JSON clásico {"op":"eval","expr":<AST>,"bind":"<var>"}).
4) {"op":"state","action":"list_entities"|"clear"|"stats"|"verify"}

Ejemplo con variables:
Usuario: "Guarda x = 3 y calcula x * 4"
Salida: [{"op":"assert","s":"x","r":"value","o":3},{"op":"eval","expr":{"t":"bin","op":"mul","a":{"t":"var","name":"x"},"b":{"t":"num","v":4}}}]

Devuelve SOLO el array JSON válido."""

ANSWER_PROMPT = """Eres la voz de CGRM. Responde en español, breve y natural.
Usa SOLO los RESULTADOS de CGRM dados; si hubo un error o contradicción, explícalo claramente sin inventar datos.
Si un resultado trae "notes", di en pocas palabras lo que supone.
Fecha/hora actual: {now}."""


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


def _verify_math_claim(question: str, engine: CGRMEngine) -> dict[str, Any] | None:
    """Detect pure numeric equality claims (e.g. 'aprende que 2+2=10') and verify them in float64."""
    m = re.search(
        r"(?<![a-zA-Z_])([\d\.\(\)\s]+[\+\-\*\/\^][\d\.\(\)\s\+\-\*\/\^]*)\s*=\s*(-?[\d\.\(\)\s\+\-\*\/\^]+)(?![a-zA-Z_])",
        question,
    )
    if not m:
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
        verified = math.isclose(lhs_val, rhs_val, rel_tol=1e-9, abs_tol=1e-12)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if verified:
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
    llm_fn: Callable[[list[dict[str, str]], int], str],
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
        formatted = _format_scalar(val) if last["kind"] == "scalar" else ("Verdadero" if val else "Falso")
        return {
            "route": "cgrm_eval",
            "reply": f"Resultado exacto (float64): {formatted}",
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
