"""Counts of a run, by backpack and by side, for people (summary.md) and for programs (summary.json)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import packs

VERDICTS = ("right", "wrong", "cut off", "unreadable", "error")


def last_of(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """One answer for each question and side. A failed call gives way to the answer that came later."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["id"], r["side"])
        if key not in out or out[key]["verdict"] == "error":
            out[key] = r
    return out


def count(questions: list[dict], got: dict, sides: list[str]) -> dict[str, Any]:
    """Only questions that were answered both alone and with the backpack are compared. The others are counted apart."""
    has = lambda q, s: (q["id"], s) in got and got[q["id"], s]["verdict"] != "error"
    asked = [q for q in questions if any((q["id"], s) in got for s in sides)]
    whole = [q for q in asked if has(q, "alone") and has(q, "with")]
    right = {s: {q["id"] for q in whole if has(q, s) and got[q["id"], s]["verdict"] == "right"} for s in sides}
    out: dict[str, Any] = {"compared": len(whole), "right": {s: len(right[s]) for s in sides}, "answered": {s: sum(has(q, s) for q in whole) for s in sides}}
    # A reply that ran out of tokens says nothing about whether the model knew, so these are the questions that compare two answers.
    ended = [q for q in whole if all(got[q["id"], s]["verdict"] in ("right", "wrong") for s in ("alone", "with"))]
    out["both_answered"] = {"questions": len(ended), **{s: sum(got[q["id"], s]["verdict"] == "right" for q in ended) for s in ("alone", "with")}}
    won = {s: right[s] & {q["id"] for q in ended} for s in ("alone", "with")}
    out |= {"right_only_with": len(won["with"] - won["alone"]), "right_only_alone": len(won["alone"] - won["with"])}
    rest = [q for q in asked if q not in whole and got.get((q["id"], "with"), {}).get("verdict") not in (None, "error")]
    if rest:
        out["with_only"] = {"asked": len(rest), "right": sum(got[q["id"], "with"]["verdict"] == "right" for q in rest)}
    return out


def build(folder: Path, questions: list[dict]) -> dict[str, Any]:
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines() if x.endswith("}")]
    got, sides = last_of(rows), run["settings"]["sides"]
    hard = [q for q in questions if not q.get("control")]
    out: dict[str, Any] = {"run": run, "packs": {p: count([q for q in hard if q["pack"] == p], got, sides) for p in packs.NAMES},
                           "all": count(hard, got, sides), "controls": count([q for q in questions if q.get("control")], got, sides), "sides": {}}
    for s in sides:
        mine = [r for (i, side), r in got.items() if side == s]
        n = max(1, sum(r["verdict"] != "error" for r in mine))
        out["sides"][s] = {"verdicts": dict(Counter(r["verdict"] for r in mine)), "tokens_in": sum(r["tokens_in"] for r in mine),
                           "tokens_out": sum(r["tokens_out"] for r in mine), "tokens_out_per_question": round(sum(r["tokens_out"] for r in mine) / n),
                           "seconds": round(sum(r["seconds"] for r in mine)), "cost": round(sum(r["cost"] for r in mine), 4)}
    asked = [r for (_, side), r in got.items() if side == "with" and r["verdict"] != "error"]
    tried = [[t for t in r["talk"] if "request" in t] for r in asked]
    out["backpack_use"] = {"answers": len(asked), "without_a_request": sum(not t for t in tried), "requests": sum(map(len, tried)),
                           "refused_requests": sum(not t["ok"] for x in tried for t in x)}
    out["cost_total"] = round(sum(r["cost"] for r in rows), 4)
    return out


def write(folder: Path, questions: list[dict], lang: str = "en") -> str:
    """Writes both files and gives back the text."""
    data = build(folder, questions)
    (folder / "summary.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    es = lang == "es"
    s, sides = data["run"]["settings"], data["run"]["settings"]["sides"]
    label = {"alone": "Solo", "with": "Con mochila", "code": "Su código"} if es else {"alone": "Alone", "with": "With backpack", "code": "Own code"}
    head = [("Mochila" if es else "Backpack"), ("Preguntas" if es else "Questions"), *(label[x] for x in sides)]
    lines = [f"# {s['model']}", "", (f"Hasta {s['tokens_per_question']} tokens por pregunta en cada lado." if es else f"Up to {s['tokens_per_question']} tokens per question on each side."), "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    # The side with its own code tool can be half done.
    cell = lambda c, x: str(c["right"][x]) if c["answered"][x] == c["compared"] else f"{c['right'][x]} / {c['answered'][x]}"
    if s["details"].get("thinking") == "off":
        lines.insert(3, "El modelo contestó sin razonar, igual en los dos lados." if es else "The model answered without thinking, the same on both sides.")
    row = lambda name, c: "| " + " | ".join([name, str(c["compared"]), *(cell(c, x) for x in sides)]) + " |"
    lines += [row(packs.NAMES[p], c) for p, c in data["packs"].items() if c["compared"]]
    lines += [row("**Total**", data["all"]), "",
              (f"Solo acierta con mochila: {data['all']['right_only_with']}. Solo acierta sin ella: {data['all']['right_only_alone']}." if es
               else f"Right only with the backpack: {data['all']['right_only_with']}. Right only without it: {data['all']['right_only_alone']}.")]
    b = data["all"]["both_answered"]
    if b["questions"] < data["all"]["compared"]:
        lines.insert(-1, (f"**Con respuesta en los dos lados: {b['questions']} preguntas. Solo acierta {b['alone']} y con mochila {b['with']}.** "
                          "En el resto, un lado se quedó sin tokens o sin respuesta, y eso no es un fallo de cálculo." if es else
                          f"**Answered on both sides: {b['questions']} questions, {b['alone']} right alone and {b['with']} right with the backpack.** "
                          "In the others one side ran out of tokens or gave no answer, which is not a wrong calculation."))
        lines.insert(-1, "")
    c = data["controls"]
    if c["compared"]:
        text = ", ".join(f"{label[x].lower()} {c['right'][x]}" for x in sides)
        lines.append((f"Preguntas fáciles que no necesitan mochila: {c['compared']}; bien {text}." if es else f"Easy questions that need no backpack: {c['compared']}; right {text}."))
    for p, c in data["packs"].items():
        if "with_only" in c:
            w = c["with_only"]
            lines.append(f"{packs.NAMES[p]}: " + (f"{w['asked']} preguntas hechas solo con mochila, {w['right']} bien. No entran en la tabla." if es
                                                   else f"{w['asked']} questions asked only with the backpack, {w['right']} right. They are not in the table."))
    lines.append("")
    for x in sides:
        d = data["sides"][x]
        others = ", ".join(f"{d['verdicts'][v]} {({'cut off': 'cortadas', 'unreadable': 'ilegibles', 'error': 'con error'}[v] if es else v)}"
                           for v in VERDICTS[2:] if d["verdicts"].get(v))
        lines.append(f"- {label[x]}: {d['tokens_out_per_question']} " + ("tokens escritos por pregunta" if es else "tokens written per question")
                     + (f", {d['cost']:.2f} $" if data["cost_total"] else "") + (f". {others}" if others else "") + ".")
    u = data["backpack_use"]
    lines.append((f"- Peticiones a la mochila: {u['requests']}, rechazadas {u['refused_requests']}. Respuestas sin usarla: {u['without_a_request']} de {u['answers']}." if es
                  else f"- Requests to the backpack: {u['requests']}, refused {u['refused_requests']}. Answers without using it: {u['without_a_request']} of {u['answers']}."))
    text = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(text, encoding="utf-8")
    return text
