"""Runs the whole test against a made-up model on this computer. It needs no key and no internet, and it spends nothing.

    python rehearse.py                    every backpack, so it needs their programs
    python rehearse.py --only cgrm        one of them

The made-up model speaks like Gemini, like Ollama and like an OpenAI-style server. It answers right or wrong on purpose, uses the backpacks
with the requests of source/checks.json, and fails in the ways a real one fails: an error, a wait, a daily limit, a lost connection, a reply
that is cut off, a reply that is blocked. Then this program checks that the grades, the money and the files are the ones they have to be.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KEY = "made-up-key-for-the-rehearsal-0123456789"
QUESTIONS = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]
CHECKS = json.loads((HERE / "source" / "checks.json").read_text(encoding="utf-8"))
MODEL = "gemini-3.8-flash"
PROBE = "How many are left? Answer with only the number."
squeeze = lambda text: " ".join(text.split())


def said(q: dict, right: bool) -> str:
    truth = q["truth"]
    if q["kind"] in ("number", "figure"):
        value = repr(truth if right else truth * 1.02 + 1)
    elif q["kind"] == "yes_no":
        yes = truth in (True, "yes")
        value = "yes" if yes == right else "no"
    elif q["kind"] == "hex":
        value = truth if right else "00000000"
    else:
        value = ", ".join(truth if right else [c for c in q["choices"] if c not in truth][:1] or truth[::-1])
    return f"I worked it out step by step.\n\nANSWER: {value}"


class Brain:
    """What the made-up model says, and what the test should make of it."""

    def __init__(self) -> None:
        self.calls = 0
        self.faults: dict[int, str] = {}
        self.obeys = "enable_thinking"  # the order not to think that the server understands
        self.odd: dict[tuple[str, str], str] = {}  # a reply that goes wrong in its own way
        self.tokens = [0, 0]
        self.seen: list[str] = []
        self.rooms: list[int | None] = []
        self.starts: dict[tuple[str, str], int] = {}
        self.lock = threading.Lock()

    def expected(self, q: dict, side: str) -> str:
        odd = self.odd.get((q["id"], side))
        if odd == "cut":
            return "cut off"
        if odd == "unreadable":
            return "unreadable"
        if side == "with":
            return "right"
        if q["kind"] == "figure":
            return "wrong"  # it gives the number and draws nothing
        return "right" if QUESTIONS.index(q) % 2 == 0 else "wrong"

    def reply(self, system: str, texts: list[str], code: bool) -> tuple[str, bool, bool]:
        """The text, whether it was cut and whether it was blocked."""
        first = squeeze(texts[0])
        if PROBE in first:
            return "34", False, False
        q = next(q for q in QUESTIONS if squeeze(q["text"]) in first)
        side = "code" if code else "with" if "<cgrm>" in system else "alone"
        turn = len(texts) // 2
        if turn == 0:
            self.starts[q["id"], side] = self.starts.get((q["id"], side), 0) + 1
        odd = self.odd.get((q["id"], side))
        if odd == "blocked once" and self.starts[q["id"], side] <= 4:
            return "", False, True
        if odd == "thinks once" and self.starts[q["id"], side] == 1:
            return f"<think>It could be that ANSWER: {q['truth']}, but", True, False
        if odd == "small memory once" and self.starts[q["id"], side] == 1:
            return "I start in a small memory. " * 100, True, False
        if odd == "cut":
            return "I start with this. " * 300, True, False
        if odd == "unreadable":
            return "I can't tell.", False, False
        check = CHECKS.get(q["id"])
        if side != "with" or not check:
            return said(q, self.expected(q, side) != "wrong"), False, False
        if odd == "bad request first":
            if turn == 0:
                return "Let me see.\n<cgrm>\n```json\n{not a request\n```\n</cgrm>", False, False
            turn -= 1
        if odd == "never stops":
            return f"<cgrm>{check['request']}</cgrm>" if turn < 5 else said(q, True), False, False
        # The end mark is left out sometimes, as small models do.
        return (f"I will use it.\n<cgrm>{check['request']}" + ("</cgrm>" if QUESTIONS.index(q) % 3 else "") if turn == 0 else said(q, True)), False, False


class Server(BaseHTTPRequestHandler):
    brain: Brain

    def log_message(self, *a: Any) -> None:
        pass

    def send(self, code: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def key_is_good(self) -> bool:
        if self.headers.get("x-goog-api-key") == KEY and KEY not in self.path:
            return True
        self.send(400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}})
        return False

    def do_GET(self) -> None:
        if self.path.startswith("/v1beta/models"):
            if self.key_is_good():
                self.send(200, {"models": [{"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]}
                                           for n in (MODEL, "gemini-3.5-flash-lite", "gemini-3.8-flash-image", "gemini-not-priced")]})
        elif self.path == "/v1/models":
            self.send(200, {"object": "list", "data": [{"id": "small", "object": "model", "owned_by": "foundry-local"},
                                                       {"id": "far", "object": "model", "owned_by": "remote"}]})
        elif self.path == "/api/tags":
            self.send(200, {"models": [{"name": "small:1b"}, {"name": "far:cloud", "remote_host": "https://ollama.com"}]})
        else:
            self.send(404, {"error": "not here"})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body, brain = json.loads(raw), self.brain
        if self.path == "/api/show":
            return self.send(200, {"capabilities": ["completion", "thinking"], "model_info": {"small.context_length": 40960}, "details": {"quantization_level": "Q4_K_M"}})
        with brain.lock:
            brain.calls += 1
            brain.seen.append(raw.decode())
            fault = brain.faults.get(brain.calls)
        if self.path.startswith("/v1beta") and not self.key_is_good():
            return None
        if fault == "error":
            return self.send(500, {"error": {"code": 500, "message": "An internal error has occurred.", "status": "INTERNAL"}})
        if fault == "wait":
            return self.send(429, {"error": {"code": 429, "message": "You exceeded your current quota.", "status": "RESOURCE_EXHAUSTED", "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "2s"}]}})
        if fault == "day":
            return self.send(429, {"error": {"code": 429, "message": "You exceeded your current quota.", "status": "RESOURCE_EXHAUSTED", "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "40000s"}]}})
        if fault == "lost":
            self.close_connection = True
            return None
        if self.path.startswith("/v1beta"):
            system = body["systemInstruction"]["parts"][0]["text"]
            texts = ["".join(p.get("text", "") for p in t["parts"]) for t in body["contents"]]
            brain.rooms.append(body["generationConfig"]["maxOutputTokens"])
            text, cut, blocked = brain.reply(system, texts, bool(body.get("tools")))
        else:
            turns = [m["content"] if isinstance(m["content"], str) else "".join(p.get("text", "") for p in m["content"]) for m in body["messages"]]
            brain.rooms.append(body.get("max_tokens") or (body.get("options") or {}).get("num_predict"))
            system, texts = "\n".join(t for m, t in zip(body["messages"], turns) if m["role"] == "system"), \
                [t for m, t in zip(body["messages"], turns) if m["role"] != "system"]
            text, cut, blocked = brain.reply(system, texts, False)
            # Like a real one, it thinks until its tokens run out unless it gets the order that it understands.
            told = {"enable_thinking": (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False,
                    "reasoning_effort": body.get("reasoning_effort") == "none", "/no_think": "/no_think" in system, "think": body.get("think") is False}
            if brain.obeys == "too old" and ("chat_template_kwargs" in body or "reasoning_effort" in body):
                return self.send(400, {"error": {"message": "the loaded runtime cannot render this model's reasoning controls; use a GenAI package"}})
            if not body.get("tools") and brain.obeys not in ("", *[w for w, on in told.items() if on]):
                text, cut = ("Thinking Process:\n\n1. **Analyze the request.** " * 30 if brain.obeys == "nothing, in the open" else "<think>Let me think about it. " * 3), True
        # Only the ones that run on this computer are told not to think.
        silent = not self.path.startswith("/v1beta") and not cut and not body.get("tools") and bool(brain.obeys)
        tokens = len(raw) // 4, len(text) // 4 + (0 if silent else 700)
        brain.tokens = [a + b for a, b in zip(brain.tokens, tokens)]
        if self.path.startswith("/v1beta"):
            parts = [] if blocked else [{"text": "A thought.", "thought": True}, {"text": text, "thoughtSignature": "c2lnbmVk"}]
            self.send(200, {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "SAFETY" if blocked else "MAX_TOKENS" if cut else "STOP"}],
                            "usageMetadata": {"promptTokenCount": tokens[0], "candidatesTokenCount": tokens[1] - 700, "thoughtsTokenCount": 700}})
        elif self.path == "/api/chat":
            self.send(200, {"message": {"role": "assistant", "content": text, "thinking": "" if body.get("think") is False else "A thought."}, "done_reason": "length" if cut else "stop",
                            "prompt_eval_count": tokens[0], "eval_count": tokens[1]})
        elif body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}
            # Cut at the limit of the test and with no word about it, or cut before by the server.
            early = text.startswith("I start in a small memory")
            if cut:
                tokens = tokens[0], 2048 if early else body["max_tokens"]
            thought = {} if text.startswith("<think>") or brain.obeys else {"reasoning_content": "A thought."}
            for piece in ({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "", **thought}, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {"content": text[:9]}, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {"content": text[9:]}, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {}, "finish_reason": "length" if early else "stop"}],
                           "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1], "total_tokens": sum(tokens)}}):
                self.wfile.write(b"data: " + json.dumps({**base, **piece}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send(200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "length" if cut else "stop"}],
                            "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}})


class Rehearsal:
    def __init__(self, only: str | None, folder: Path, opencode: bool) -> None:
        self.only, self.folder, self.opencode, self.faults = only, folder, opencode, 0
        self.questions = [q for q in QUESTIONS if not only or q["pack"] in only.split(",")]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.address = f"http://127.0.0.1:{self.server.server_port}"

    def check(self, what: str, good: bool, more: Any = "") -> None:
        self.faults += not good
        print(f"  {'ok   ' if good else 'WRONG'} {what}{'' if good else f'  {more}'}", flush=True)

    def run(self, name: str, *args: str, typed: str = "", env: dict | None = None) -> subprocess.CompletedProcess[str]:
        extra = json.dumps({"provider": {"fake": {"npm": "@ai-sdk/openai-compatible", "name": "fake", "options": {"baseURL": self.address + "/v1", "apiKey": "x"},
                                                  "models": {"small": {"name": "small"}}}}})
        env = {**os.environ, "PYTHONUTF8": "1", "GEMINI_API_KEY": KEY, "CGRM_BENCH_GEMINI_URL": self.address + "/v1beta", "OLLAMA_BENCH_URL": self.address,
               "CGRM_BENCH_RESULTS": str(self.folder / name), "CGRM_BENCH_PAUSE": "0.01", "CGRM_BENCH_OPENCODE_CONFIG": extra,
               "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", **(env or {})}
        done = subprocess.run([sys.executable, str(HERE / "run.py"), *args, *(["--only", self.only] if self.only and "--only" not in args else [])],
                              input=typed, capture_output=True, text=True, encoding="utf-8", env=env)
        if "Traceback" in done.stderr:
            print(done.stdout[-1500:], done.stderr[-3000:])
        return done

    def rows(self, name: str) -> list[dict]:
        path = next((self.folder / name).glob("*/answers.jsonl"))
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    def summary(self, name: str) -> dict:
        return json.loads(next((self.folder / name).glob("*/summary.json")).read_text(encoding="utf-8"))

    def grades(self, name: str, brain: Brain, sides: list[str], skip: set[tuple[str, str]] = frozenset()) -> None:
        """Every question once on every side, with the grade that it had to have."""
        good = [r for r in self.rows(name) if r["verdict"] != "error"]
        got = {(r["id"], r["side"]): r for r in good}
        want = {(q["id"], s): brain.expected(q, s) for q in self.questions for s in sides if (q["id"], s) not in skip}
        self.check(f"{len(want)} answers, each one asked once", len(good) == len(got) and set(got) == set(want), (len(good), len(got), sorted(set(want) ^ set(got))[:5]))
        bad = [(k, v, got[k]["verdict"], got[k]["remark"], got[k]["read"]) for k, v in want.items() if k in got and got[k]["verdict"] != v]
        self.check("every grade is the one it had to be", not bad, bad)

    def no_key(self, name: str) -> None:
        where = [p for p in (self.folder / name).rglob("*") if p.is_file()]
        texts = {p.name: p.read_bytes() for p in where if p.suffix != ".zip"}
        for p in where:
            if p.suffix == ".zip":
                with zipfile.ZipFile(p) as z:
                    texts |= {f"{p.name}/{n}": z.read(n) for n in z.namelist()}
        self.check(f"the key is in none of the {len(texts)} files", not [n for n, t in texts.items() if KEY.encode() in t])

    def gemini(self) -> None:
        print("Gemini: every kind of failure, several starts")
        brain = Server.brain = Brain()
        ids = [q["id"] for q in self.questions]
        prices = json.loads((HERE / "prices.json").read_text(encoding="utf-8"))["models"][MODEL]
        hard = [i for i in ids if i in CHECKS]
        brain.faults = {3: "error", 6: "wait", 9: "lost", 22: "day"}
        brain.odd = {(hard[1], "with"): "bad request first", (hard[2], "with"): "never stops", (hard[3], "alone"): "cut", (hard[4], "alone"): "unreadable",
                     (hard[5], "alone"): "blocked once"}
        base = ("--provider", "gemini", "--model", MODEL, "--yes", "--lang", "en")
        one = self.run("gemini", *base, "--limit", "50")
        self.check("the daily limit stops it and says so", one.returncode == 1 and "daily limit" in one.stdout and brain.calls == 22, (brain.calls, one.stdout[-600:]))
        before = len(self.rows("gemini"))
        # A power cut in the middle of a line.
        with next((self.folder / "gemini").glob("*/answers.jsonl")).open("a", encoding="utf-8") as fh:
            fh.write('{"id": "' + ids[-1] + '", "side": "alone", "verd')
        spent = sum(r["cost"] for r in self.rows("gemini"))
        # Enough for the first call that is left and not for all of them.
        room = 1.15 * 16384 * max(p["output"] for p in prices) / 1e6
        two = self.run("gemini", *base, "--limit", str(round(spent + room, 4)))
        now = sum(r["cost"] for r in self.rows("gemini"))
        self.check("it goes on from there, up to its spending limit", two.returncode == 1 and "spending limit" in two.stdout and len(self.rows("gemini")) > before
                   and now <= spent + room, (spent, now, two.stdout[-600:]))
        # A question that failed is asked again on the next start.
        for _ in range(4):
            three = self.run("gemini", *base, "--limit", "50")
            if " 0 left" in three.stdout:
                break
        self.check("the last start ends the test", three.returncode == 0 and " 0 left" in three.stdout, three.stdout[-900:])
        self.grades("gemini", brain, ["alone", "with"])
        rows = self.rows("gemini")
        self.check("one folder for all of it", len(list((self.folder / "gemini").glob("*/run.json"))) == 1)
        real = [brain.tokens[0] * p["input"] / 1e6 + brain.tokens[1] * p["output"] / 1e6 for p in prices]
        total = self.summary("gemini")["cost_total"]
        self.check("its count of the money is never under the real one, and only the lost call makes it higher",
                   any(-1e-3 <= total - r <= 0.17 for r in real), (total, real))
        bodies = [json.loads(x) for x in brain.seen]
        self.check("both sides get the same settings", {json.dumps(b["generationConfig"]["thinkingConfig"]) for b in bodies} == {'{"thinkingLevel": "medium"}'}
                   and max(brain.rooms) == 16384 and not any("tools" in b or "temperature" in b["generationConfig"] for b in bodies))
        self.check("the key travels only in its header", not any(KEY in x for x in brain.seen))
        rows = [r for r in rows if r["verdict"] != "error"]  # without the ones that a stop left half done
        tricky = next(r for r in rows if r["id"] == hard[1] and r["side"] == "with")
        self.check("a refused request is told to the model, which corrects it", [t["ok"] for t in tricky["talk"] if "request" in t] == [False, True])
        never = next(r for r in rows if r["id"] == hard[2] and r["side"] == "with")
        self.check("no question gets more than 5 requests", sum("request" in t for t in never["talk"]) == 5)
        self.check("a thought is not part of the answer", not any("A thought." in t.get("model", "") for r in rows for t in r["talk"]))
        self.no_key("gemini")
        print(three.stdout.split("left.", 1)[-1])

        wrong = self.run("bad-key", *base, "--limit", "50", env={"GEMINI_API_KEY": KEY[:-1] + "X"})
        self.check("a wrong key stops before the first question", wrong.returncode == 1 and "API key not valid" in wrong.stdout and KEY[:-1] not in wrong.stdout, wrong.stdout)

    def talk(self) -> None:
        print("Gemini: the questions that a person answers, in Spanish, and the side with its own code tool")
        brain = Server.brain = Brain()
        name = [q["id"] for q in self.questions][0]
        no = self.run("talk", "--lang", "es", "--only", name, typed="2\n1\nn\n\nn\n")
        self.check("nothing is asked before the person agrees to the cost", no.returncode == 0 and brain.calls == 0 and "Coste probable" in no.stdout, no.stdout)
        self.run("talk", "--lang", "es", "--only", name, typed="2\n1\nn\n2,5\ns\ns\n")
        yes = self.run("talk", "--lang", "es", "--only", name, typed="2\n1\ns\n2,5\ns\ns\n")
        self.check("the third side is added later to the same run", brain.calls == len(self.rows("talk")) + 1 == 4, brain.calls)
        self.check("it runs with a yes", yes.returncode == 0 and "listo para enviarlo" in yes.stdout, yes.stdout + yes.stderr)
        self.questions, kept = [q for q in self.questions if q["id"] == name], self.questions
        self.grades("talk", brain, ["alone", "with", "code"])
        self.questions = kept
        print(yes.stdout)

    def ollama(self) -> None:
        print("Ollama: a model that can't see")
        brain = Server.brain = Brain()
        brain.obeys = "think"
        done = self.run("ollama", "--provider", "ollama", "--model", "small:1b", "--yes", "--lang", "en")
        self.check("it ends", done.returncode == 0, done.stdout[-900:] + done.stderr[-900:])
        blind = {(q["id"], "alone") for q in self.questions if q.get("picture")}
        self.grades("ollama", brain, ["alone", "with"], blind)
        self.check("it costs nothing and asks for no limit", self.summary("ollama")["cost_total"] == 0 and "cost" not in done.stdout.lower())
        self.check("the memory of the model is set", all(json.loads(x)["options"]["num_ctx"] == 32768 for x in brain.seen))
        self.check("it is told not to think in every call, with a limit to match", all(json.loads(x)["think"] is False for x in brain.seen)
                   and max(r for r in brain.rooms if r) == 4096)

    def address_of_your_own(self) -> None:
        print("An OpenAI-style server")
        brain = Server.brain = Brain()
        hard = [q["id"] for q in self.questions if q["id"] in CHECKS]
        brain.odd = {(hard[0], "alone"): "cut", (hard[1], "with"): "cut", (hard[2], "alone"): "small memory once", (hard[3], "with"): "thinks once"}
        typed = f"4\n{self.address}/v1\ns\ns\ns\n"
        done = self.run("url", "--lang", "es", typed=typed)
        self.check("a reply that the server cut too soon is the server's fault, and it says so", "cut the reply at 2048 tokens" in done.stdout
                   and sum(r["verdict"] == "error" for r in self.rows("url")) == 2, done.stdout[-1500:])
        self.check("a model that thinks again in the middle of the test is not counted and is asked again", "thinks again" in done.stdout)
        done = self.run("url", "--lang", "es", typed=typed)
        self.check("it ends", done.returncode == 0, done.stdout[-900:] + done.stderr[-900:])
        self.grades("url", brain, ["alone", "with"])
        both = self.summary("url")["all"]["both_answered"]["questions"]
        self.check("the questions where one side was cut are left out of the clean comparison", both == len(hard) - 2, both)
        calls = [json.loads(x) for x in brain.seen]
        self.check("every call carries the order not to think, the same on both sides", all(c.get("chat_template_kwargs") == {"enable_thinking": False} for c in calls))
        self.check("the results say that it didn't think", json.loads(next((self.folder / "url").glob("*/run.json")).read_text(encoding="utf-8"))["settings"]
                   ["details"]["thinking"] == "off" and "sin razonar" in done.stdout and "no-thinking" in str(next((self.folder / "url").glob("*.zip"))))
        print(done.stdout[done.stdout.index("# small"):])

    def orders(self) -> None:
        print("A server that understands another order, one that ignores all of them, one that is too old, and a model of the cloud")
        name = [q["id"] for q in self.questions if q["id"] in CHECKS][0]
        args = ("--provider", "url", "--url", self.address + "/v1", "--model", "small", "--yes", "--lang", "es", "--only", name)
        for way in ("reasoning_effort", "/no_think"):
            brain = Server.brain = Brain()
            brain.obeys = way
            done = self.run(f"order{len(way)}", *args)
            self.check(f"it finds the order that works: {way}", done.returncode == 0 and len(self.rows(f"order{len(way)}")) == 2
                       and all(r["verdict"] != "error" for r in self.rows(f"order{len(way)}")), done.stdout[-900:])
        brain = Server.brain = Brain()
        brain.obeys = "nothing"
        start = time.perf_counter()
        done = self.run("deaf", *args)
        self.check("with a server that ignores them it stops at once, asks no question and says what to change", done.returncode == 1 and brain.calls == 3
                   and max(brain.rooms) == 300 and time.perf_counter() - start < 20 and not list((self.folder / "deaf").glob("*")) and "Reasoning Budget" in done.stdout, done.stdout)
        print(done.stdout)
        brain = Server.brain = Brain()
        brain.obeys = "nothing, in the open"
        done = self.run("open", *args)
        self.check("it also sees the thinking that a server leaves inside the answer", done.returncode == 1 and brain.calls == 3, done.stdout)
        brain = Server.brain = Brain()
        brain.obeys = "too old"
        done = self.run("old", *args)
        self.check("with an engine that is too old it says to update it", done.returncode == 1 and "demasiado antiguo" in done.stdout, done.stdout)
        print(done.stdout)
        brain = Server.brain = Brain()
        brain.obeys = "nothing"
        done = self.run("think", *args, "--think", "--budget", "500")
        self.check("with --think it lets it think, in a folder of its own", done.returncode == 0 and {r["verdict"] for r in self.rows("think")} == {"cut off"}
                   and all("<think>" not in t["model"] and t["thinking"] for r in self.rows("think") for t in r["talk"])
                   and "no-thinking" not in str(next((self.folder / "think").glob("*.zip"))), done.stdout)
        brain = Server.brain = Brain()
        done = self.run("far", "--provider", "url", "--url", self.address + "/v1", "--model", "far", "--yes", "--lang", "es")
        self.check("a model of the cloud is not taken for a free one", done.returncode == 1 and brain.calls == 0 and "nube" in done.stdout, done.stdout)

    def with_opencode(self) -> None:
        print("OpenCode, with the made-up model behind it")
        brain = Server.brain = Brain()
        brain.obeys = ""  # its models are not told anything about thinking
        some = [q["id"] for q in self.questions if q["id"] in CHECKS][:2]
        self.questions, kept = [q for q in self.questions if q["id"] in some], self.questions
        done = self.run("opencode", "--provider", "opencode", "--model", "fake/small", "--yes", "--limit", "1", "--lang", "en", "--only", ",".join(some))
        self.check("it ends", done.returncode == 0, done.stdout[-1500:] + done.stderr[-900:])
        self.grades("opencode", brain, ["alone", "with"])
        self.check("the model is offered no tool of OpenCode", not any(json.loads(x).get("tools") for x in brain.seen))
        self.questions = kept


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="names of backpacks, with commas")
    ap.add_argument("--opencode", action="store_true", help="also through the OpenCode program, which has to be installed")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(prefix="cgrm-rehearsal-") as folder:
        r = Rehearsal(args.only, Path(folder), args.opencode)
        r.gemini()
        r.talk()
        r.ollama()
        r.address_of_your_own()
        r.orders()
        if args.opencode:
            r.with_opencode()
    print("The rehearsal went well." if not r.faults else f"{r.faults} things are wrong.")
    return 1 if r.faults else 0


if __name__ == "__main__":
    sys.exit(main())
