"""Same model, same question, with and without CGRM.

    python benchmarks/compare.py --url http://localhost:1337/v1/chat/completions --model qwen3.5-9b-generic-gpu

Works with any OpenAI-compatible server. If it needs a key, put it in CGRM_BENCH_KEY.

What keeps it fair:
  * Both sides may write the same number of tokens per question (--max-tokens), retries included.
  * Both sides use the same model settings, and the same reader grades both (grading.py).
  * An answer that ran out of tokens is reported as "cut off". It is not an error of arithmetic.
  * Every reply is saved, so anyone can check the grade.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grading import grade_number, grade_yes_no  # noqa: E402
from questions import Question, build  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VERDICTS = ("right", "wrong", "cut off", "unreadable", "error")
ALONE_PROMPT = (
    "Work out the answer. End with one line that starts with ANSWER: followed by the number, as an exact fraction "
    "or with at least 7 significant digits, or by yes or no if the question asks for that."
)


class Model:
    """Calls the server and keeps each question inside its token budget."""

    def __init__(self, url: str, name: str, budget: int, thinking: bool, timeout: int) -> None:
        self.url, self.name, self.budget, self.thinking, self.timeout = url, name, budget, thinking, timeout
        self.key = os.environ.get("CGRM_BENCH_KEY", "")
        self.start()

    def start(self) -> None:
        self.used, self.seconds, self.cut, self.replies = 0, 0.0, False, []

    def __call__(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> str:
        room = self.budget - self.used
        if room <= 0:
            self.cut = True
            return ""
        # CGRM asks for less than the budget in each call. It gets all the room left, like the lone model.
        body = {"model": self.name, "messages": messages, "temperature": 0, "max_tokens": room}
        if not self.thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        t0 = time.perf_counter()
        with urllib.request.urlopen(
            urllib.request.Request(self.url, json.dumps(body).encode(), headers), timeout=self.timeout
        ) as resp:
            data = json.load(resp)
        self.seconds += time.perf_counter() - t0
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        tokens = (data.get("usage") or {}).get("completion_tokens")
        self.used += int(tokens) if tokens is not None else max(1, len(text) // 4)
        self.cut = choice.get("finish_reason") == "length"
        self.replies.append(text)
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def grade(q: Question, text: str) -> tuple[str, Any]:
    return grade_number(text, float(q.truth)) if q.kind == "number" else grade_yes_no(text, bool(q.truth))


def cgrm_answer(turn: dict[str, Any]) -> str:
    """The value CGRM calculated, as text for the same reader. Without one, what the model said."""
    if turn.get("route") == "cgrm_verify":
        return f"ANSWER: {'yes' if turn['verified'] else 'no'}"
    last = turn["results"][-1] if turn.get("results") else {}
    if last.get("ok") and last.get("kind") == "bool":
        return f"ANSWER: {'yes' if last['value'] else 'no'}"
    if last.get("ok") and last.get("kind") in ("scalar", "dual"):
        return f"ANSWER: {float(last['value'])!r}"
    return turn.get("reply") or ""


def record(model: Model, q: Question, text: str, **extra: Any) -> dict[str, Any]:
    verdict, read = grade(q, text)
    if model.cut and verdict != "right":
        verdict = "cut off"
    return {"verdict": verdict, "read": read, "tokens": model.used, "seconds": round(model.seconds, 2),
            "replies": model.replies, **extra}


def failed(model: Model, exc: Exception) -> dict[str, Any]:
    return {"verdict": "error", "read": None, "tokens": model.used, "seconds": round(model.seconds, 2),
            "replies": model.replies, "error": f"{type(exc).__name__}: {exc}"}


def load_engine() -> Any:
    import torch

    from cgrm.engine import CGRMEngine
    from cgrm.model import CGRMCompleteModel

    brain, weights = CGRMCompleteModel(dim=128), ROOT / "cgrm_brain_weights.pt"
    if weights.exists():
        brain.load_brain(torch.load(str(weights), map_location="cpu", weights_only=True))
    return CGRMEngine(brain)


def summary(rows: list[dict[str, Any]]) -> str:
    lines = []
    for side, label in (("alone", "Alone"), ("with_cgrm", "With CGRM")):
        count = Counter(r[side]["verdict"] for r in rows)
        shown = ", ".join(f"{count[v]} {v}" for v in VERDICTS if count[v])
        lines.append(f"{label:<10} {shown}  ({sum(r[side]['tokens'] for r in rows)} tokens)")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:1337/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=4000, help="per question, the same for both sides")
    ap.add_argument("--thinking", action="store_true", help="let the model think before it answers, on both sides")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per call")
    ap.add_argument("--every", type=int, default=1, metavar="N", help="ask one question out of every N, for a quick try")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results")
    args = ap.parse_args()

    from cgrm.hybrid import run_turn

    engine = load_engine()
    model = Model(args.url, args.model, args.max_tokens, args.thinking, args.timeout)
    questions = build()[:: args.every]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    started = datetime.now(timezone.utc)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{re.sub(r'[^A-Za-z0-9.]+', '-', args.model)}-{started:%Y%m%d-%H%M%S}.jsonl"

    rows: list[dict[str, Any]] = []
    with path.open("w", encoding="utf-8") as fh:
        meta = {"model": args.model, "max_tokens": args.max_tokens, "thinking": args.thinking,
                "engine_commit": commit, "started": started.isoformat(timespec="seconds"), "questions": len(questions)}
        fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for q in questions:
            model.start()
            try:
                text = model([{"role": "system", "content": ALONE_PROMPT}, {"role": "user", "content": q.text}])
                alone = record(model, q, text)
            except Exception as exc:  # a failed call is reported, never counted as a wrong answer
                alone = failed(model, exc)

            engine.execute_json(json.dumps({"op": "state", "action": "clear"}))
            model.start()
            try:
                turn = run_turn(q.text, engine, [], llm_fn=model, max_retries=2)
                helped = record(model, q, cgrm_answer(turn), used_cgrm=bool(turn.get("results")),
                                commands=turn.get("commands"), engine_ms=turn.get("cgrm_ms"), retries=turn.get("retries"))
            except Exception as exc:
                helped = failed(model, exc)

            row = {"id": q.id, "question": q.text, "right_answer": q.truth, "alone": alone, "with_cgrm": helped}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            print(f"{q.id:<10} alone: {alone['verdict']:<11} with CGRM: {helped['verdict']}", flush=True)

    print(f"\n{args.model}, {len(rows)} questions, up to {args.max_tokens} tokens each\n{summary(rows)}\n\nEvery reply: {path}")


if __name__ == "__main__":
    main()
