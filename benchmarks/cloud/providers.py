"""Ways to ask a model: Gemini, Ollama, any OpenAI-style address, and the models inside OpenCode.

Each one takes the same messages and gives back a Reply. None of them writes the key anywhere: it travels only in a header.
"""
from __future__ import annotations

import base64
import http.client as http_client
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Message:
    role: str  # "user" or "model"
    text: str
    picture: Path | None = None
    raw: Any = None  # the reply as the server wrote it, to send it back whole


@dataclass
class Reply:
    text: str
    tokens_in: int
    tokens_out: int  # with the ones for thinking
    cut: bool = False
    cost: float | None = None  # only when the server says it
    raw: Any = None
    thinking: str = ""


class Failed(Exception):
    """This call did not work. `billed` is true when the model may have worked and charged for it."""

    def __init__(self, text: str, billed: bool = False) -> None:
        super().__init__(text)
        self.billed = billed


class TooSmall(Failed):
    """The server ended the reply, or refused the conversation, before the limit of the test: its memory for the model is smaller.
    That says nothing about the model, so the question is not counted, and it is asked again on the next start."""


class Thinks(Failed):
    """The model was told not to think, and it thought."""


class KeepsThinking(Exception):
    """No way of asking for answers without thinking worked with this server."""

    def __init__(self, seen: list[str]) -> None:
        super().__init__("; ".join(seen))
        self.seen = seen


class Stop(Exception):
    """No other call will work now: a bad key, a daily limit, a model that isn't there."""


class Wait(Exception):
    """Too many calls in a short time."""

    def __init__(self, seconds: float) -> None:
        super().__init__(f"wait {seconds:.0f} s")
        self.seconds = seconds


def http(url: str, body: dict | None = None, headers: dict | None = None, timeout: float = 600) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")
        try:
            error = json.loads(text)
        except ValueError:
            error = {}
        raise _refused(e.code, error, text, e.headers.get("Retry-After")) from None
    except TimeoutError:
        raise Failed("no answer in time", billed=True) from None
    except urllib.error.URLError as e:
        raise Failed(f"no connection: {e.reason}", billed=isinstance(e.reason, TimeoutError)) from None
    except (OSError, ValueError) as e:
        raise Failed(f"broken answer: {type(e).__name__}", billed=True) from None


def http_stream(url: str, body: dict, headers: dict, timeout: float) -> dict[str, Any]:
    """The same call with the reply in pieces, put together as if it had come whole. A program between this one and the model can close
    a connection that stays silent for minutes while the model thinks."""
    req = urllib.request.Request(url, json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(),
                                 {"Content-Type": "application/json", **headers})
    text, thinking, reason, use = [], [], None, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if "json" in (resp.headers.get("Content-Type") or ""):
                return json.load(resp)
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                piece = json.loads(data)
                if piece.get("error"):
                    raise Failed(f"the server stopped: {str(piece['error'])[:300]}", billed=True)
                use = piece.get("usage") or use
                for choice in piece.get("choices") or []:
                    said = choice.get("delta") or {}
                    text.append(said.get("content") or "")
                    thinking.append(said.get("reasoning_content") or said.get("reasoning") or "")
                    reason = choice.get("finish_reason") or reason
    except urllib.error.HTTPError as e:
        said = e.read().decode("utf-8", "replace")
        try:
            error = json.loads(said)
        except ValueError:
            error = {}
        raise _refused(e.code, error, said, e.headers.get("Retry-After")) from None
    except TimeoutError:
        raise Failed("no answer in time", billed=True) from None
    except urllib.error.URLError as e:
        raise Failed(f"no connection: {e.reason}", billed=isinstance(e.reason, TimeoutError)) from None
    except (OSError, ValueError, http_client.HTTPException) as e:
        raise Failed(f"broken answer: {type(e).__name__}", billed=True) from None
    if reason is None and use is None:
        raise Failed("the answer ended in the middle", billed=True)
    return {"choices": [{"message": {"content": "".join(text), "reasoning_content": "".join(thinking)}, "finish_reason": reason}], "usage": use}


def without_thinking(text: str) -> tuple[str, str]:
    """The reply and the thinking that some servers leave inside it, also when it was cut before its end mark."""
    inside = re.findall(r"<think>(.*?)(?:</think>|\Z)", text, re.S)
    text = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.S)
    if "</think>" in text:  # the start mark was part of the question
        before, text = text.rsplit("</think>", 1)
        inside.append(before)
    return text, "\n".join(inside)


def _refused(code: int, error: Any, text: str, after: str | None) -> Exception:
    inner = error.get("error") if isinstance(error, dict) else None
    inner = inner if isinstance(inner, dict) else {}
    said = str(inner.get("message") or (error.get("error") if isinstance(error, dict) else "") or text)[:300]
    if code == 429:
        details = [d for d in inner.get("details") or [] if isinstance(d, dict)]
        quotas = json.dumps([d.get("violations") for d in details])
        if re.search(r"per_?day|daily", quotas + said, re.I):
            return Stop(f"daily limit: {said}")
        waits = [m[1] for d in details if (m := re.match(r"([\d.]+)s$", str(d.get("retryDelay", ""))))]
        seconds = float(waits[0]) if waits else float(after) if after and after.isdigit() else 30.0
        return Wait(min(seconds + 1, 120))
    if code in (401, 402, 403, 404) or (code == 400 and re.search(r"api.?key", said, re.I)):
        return Stop(f"HTTP {code}: {said}")
    if code == 400:
        # The same request would fail again on every question.
        return Stop(f"HTTP 400: {said}")
    return Failed(f"HTTP {code}: {said}")


def encoded(picture: Path) -> str:
    return base64.b64encode(picture.read_bytes()).decode()


# Ways to ask a server for answers without thinking. Each one is tried, and what it does is looked at, because a server can ignore it.
# Atomic Chat hands the first two on to its engines. The third is an order of Qwen3 in the text itself.
WAYS: dict[str, dict[str, Any]] = {
    "enable_thinking": {"chat_template_kwargs": {"enable_thinking": False}},
    "reasoning_effort": {"reasoning_effort": "none"},
    "/no_think": {},
}
PROBE = "A box holds 17 red pens and 26 blue pens, and 9 of them are taken out. How many are left? Answer with only the number."
PROBE_ROOM = 300


@dataclass
class Provider:
    model: str
    name = ""
    pays = False  # the calls can cost money
    sees = True  # it can take a picture
    keeps_limit = True  # it stops the model at the number of tokens that it is told
    details: dict[str, Any] = field(default_factory=dict)

    def ask(self, system: str, messages: list[Message], room: int, code: bool = False) -> Reply:
        raise NotImplementedError

    def close(self) -> None:
        """Called when the run ends."""

    quiet = ""  # how the model was told not to think

    def hushed(self, system: str) -> str:
        return system + "\n\n/no_think" if self.quiet == "/no_think" else system

    def still_thinks(self, text: str, thinking: str, wrote: int) -> bool:
        # A server can hide the thinking and still count it, or leave it in the answer: Qwen3.5 opens its own with these words.
        return bool(thinking.strip()) or wrote > 60 + len(text) or text.lstrip("\n *#").startswith("Thinking Process")

    def stop_thinking(self, ways: list[str]) -> None:
        """Asks something small in each way until the model answers it without thinking. It takes seconds."""
        seen = []
        for way in ways:
            self.quiet = way
            try:
                reply = self.ask("You are a helpful assistant.", [Message("user", PROBE)], PROBE_ROOM)
                if 0 < len(reply.text.strip()) < 100 and not reply.cut:
                    self.details |= {"thinking": "off", "thinking_turned_off_with": way}
                    return
                seen.append(f"{way}: it did not answer with only a number: {reply.text.strip()[:60]!r}")
            except Thinks:
                seen.append(f"{way}: it went on thinking")
            except TooSmall as e:
                seen.append(f"{way}: {e}")
            except (Failed, Stop) as e:
                if not re.match(r"HTTP (400|422|5\d\d)", str(e)):
                    raise  # no connection, no such model: another way would not help
                seen.append(f"{way}: {e}")
        raise KeepsThinking(seen)


class Gemini(Provider):
    name, pays = "gemini", True
    base = os.environ.get("CGRM_BENCH_GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta")

    def __init__(self, model: str, key: str, thinking: str = "medium") -> None:
        super().__init__(model, details={"thinking": thinking})
        self.key, self.thinking = key, thinking

    @classmethod
    def models(cls, key: str) -> list[str]:
        """Costs nothing, and shows at once whether the key works."""
        found = http(f"{cls.base}/models?pageSize=1000", headers={"x-goog-api-key": key}, timeout=30).get("models", [])
        skip = re.compile(r"tts|image|live|audio|embedding|robotics|computer|translate")
        return [m["name"].removeprefix("models/") for m in found
                if "generateContent" in m.get("supportedGenerationMethods", []) and "gemini" in m["name"] and not skip.search(m["name"])]

    def ask(self, system, messages, room, code=False):
        turns = []
        for m in messages:
            if m.raw is not None:
                turns.append(m.raw)
                continue
            parts: list[dict] = [{"text": m.text}]
            if m.picture:
                parts.insert(0, {"inlineData": {"mimeType": "image/png", "data": encoded(m.picture)}})
            turns.append({"role": m.role, "parts": parts})
        settings: dict[str, Any] = {"maxOutputTokens": room}
        if not self.model.startswith("gemini-2"):
            settings["thinkingConfig"] = {"thinkingLevel": self.thinking}
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": turns, "generationConfig": settings}
        if code:
            body["tools"] = [{"codeExecution": {}}]
        data = http(f"{self.base}/models/{self.model}:generateContent", body, {"x-goog-api-key": self.key})
        use = data.get("usageMetadata") or {}
        count = lambda *names: sum(int(use.get(n) or 0) for n in names)
        said = (data.get("candidates") or [{}])[0]
        content = said.get("content") or {}
        text = "".join(p.get("text", "") for p in content.get("parts") or [] if not p.get("thought"))
        reason = said.get("finishReason", "")
        reply = Reply(text, count("promptTokenCount", "toolUsePromptTokenCount"), count("candidatesTokenCount", "thoughtsTokenCount"),
                      cut=reason == "MAX_TOKENS", raw=content if content.get("parts") else None)
        if reason not in ("STOP", "MAX_TOKENS") and not text:
            blocked = (data.get("promptFeedback") or {}).get("blockReason")
            raise Unusable(f"Gemini gave no text ({reason or blocked or 'no reason'})", reply)
        return reply


class Unusable(Failed):
    """The model worked and nothing can be read from it. Its tokens still count."""

    def __init__(self, text: str, reply: Reply) -> None:
        super().__init__(text)
        self.reply = reply


class Ollama(Provider):
    name = "ollama"
    base = os.environ.get("OLLAMA_BENCH_URL", "http://127.0.0.1:11434")

    def __init__(self, model: str, context: int = 32768) -> None:
        super().__init__(model)
        shown = http(f"{self.base}/api/show", {"model": model}, timeout=30)
        self.sees = "vision" in (shown.get("capabilities") or [])
        limit = next((v for k, v in (shown.get("model_info") or {}).items() if k.endswith(".context_length")), context)
        self.context = min(context, int(limit))
        self.can_think = "thinking" in (shown.get("capabilities") or [])
        self.details = {"context": self.context, "sees_pictures": self.sees, "quantization": (shown.get("details") or {}).get("quantization_level")}

    @classmethod
    def models(cls) -> list[str]:
        found = http(f"{cls.base}/api/tags", timeout=10).get("models", [])
        return [m["name"] + ("  [cloud]" if m.get("remote_host") else "") for m in found]

    def ask(self, system, messages, room, code=False):
        turns: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            turn: dict[str, Any] = {"role": "assistant" if m.role == "model" else "user", "content": m.text}
            if m.picture and self.sees:
                turn["images"] = [encoded(m.picture)]
            turns.append(turn)
        # Without num_ctx Ollama cuts a long conversation without a word.
        options = {"num_predict": room, "num_ctx": self.context, "temperature": 0, "seed": 1}
        body = {"model": self.model, "messages": turns, "stream": False, "options": options, "keep_alive": "15m"}
        if self.quiet and self.can_think:
            body["think"] = False
        data = http(f"{self.base}/api/chat", body, timeout=3600)
        said = data.get("message") or {}
        text, inside = without_thinking(said.get("content") or "")
        wrote, cut = int(data.get("eval_count") or 0), data.get("done_reason") == "length"
        if self.quiet and self.still_thinks(text, (said.get("thinking") or "") + inside, wrote):
            raise Thinks("The model thinks again although it was told not to.")
        if cut and wrote < 0.9 * room:
            raise TooSmall(f"Ollama cut the reply at {wrote} tokens, because the conversation filled the memory of the model ({self.context} tokens).")
        return Reply(text, int(data.get("prompt_eval_count") or 0), wrote, cut=cut, thinking=(said.get("thinking") or "") + inside)


class OpenAIStyle(Provider):
    """Atomic Chat, LM Studio, llama.cpp, OpenCode Zen with a key, and others."""
    name, pays = "url", True
    here = "http://127.0.0.1:1337/v1"

    def __init__(self, model: str, url: str, key: str = "", sees: bool = False) -> None:
        super().__init__(model, details={"url": url, "sees_pictures": sees})
        self.url, self.key, self.sees = url.rstrip("/"), key, sees
        if not self.url.endswith("/chat/completions"):
            self.url += "/chat/completions"
        # A model on this computer is free, and it can take long.
        self.local = urllib.parse.urlsplit(self.url).hostname in ("127.0.0.1", "localhost", "::1")
        self.pays = not self.local or bool(key)

    @classmethod
    def models(cls, url: str) -> dict[str, bool]:
        """Each model, and whether it runs here. Atomic Chat also lists the ones of the cloud services that the person connected, which cost
        money, and calls their owner remote."""
        found = http(url.rstrip("/").removesuffix("/chat/completions") + "/models", timeout=10)
        return {m["id"]: m.get("owned_by") != "remote" for m in found.get("data") or []}

    def ask(self, system, messages, room, code=False):
        turns: list[dict] = [{"role": "system", "content": self.hushed(system)}]
        for m in messages:
            content: Any = m.text
            if m.picture and self.sees:
                content = [{"type": "text", "text": m.text}, {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded(m.picture)}"}}]
            turns.append({"role": "assistant" if m.role == "model" else "user", "content": content})
        head = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        if self.local:
            head["x-atomic-compaction"] = "off"  # Atomic Chat would shorten a long conversation without a word
        try:
            data = http_stream(self.url, {"model": self.model, "messages": turns, "max_tokens": room, **WAYS.get(self.quiet, {})}, head, timeout=3600 if self.local else 600)
        except Stop as e:
            if re.search(r"HTTP 400.*(context|n_ctx|too long)", str(e), re.I | re.S):
                raise TooSmall(f"The conversation does not fit in the memory that the server gives the model. {e}") from None
            raise
        choice = (data.get("choices") or [{}])[0]
        said = choice.get("message") or {}
        text, inside = without_thinking(said.get("content") or "")
        thinking = (said.get("reasoning_content") or said.get("reasoning") or "") + inside
        use = data.get("usage") or {}
        wrote = int(use.get("completion_tokens") or max(1, (len(text) + len(thinking)) // 4))
        if self.quiet and self.still_thinks(text, thinking, wrote):
            raise Thinks("The model thinks again although it was told not to.")
        # Not every server says that it was the limit that ended the reply.
        cut = choice.get("finish_reason") == "length" or wrote >= room
        if cut and use.get("completion_tokens") and wrote < 0.9 * room:
            raise TooSmall(f"The server cut the reply at {wrote} tokens and the test allows {room}. Give the model more memory (context) in its program.")
        return Reply(text, int(use.get("prompt_tokens") or 0), wrote, cut=cut, thinking=thinking)


class OpenCode(Provider):
    """The models that OpenCode reaches, asked through its own program with every tool of it denied.

    OpenCode adds a few lines of its own to the instructions (the folder, the date, the model's name), and it does not take a limit of
    tokens for each question. Both sides get the same, and a reply over the limit is counted as cut off. That is why its results are
    a comparison of their own and are never put next to the others.
    """
    name, pays, keeps_limit = "opencode", True, False

    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.program = opencode_program()
        self.version = _opencode(self.program, "--version").stdout.strip().rsplit(" ", 1)[-1].lstrip("v")
        self.new = not self.version.startswith("1.")
        self.folder = tempfile.TemporaryDirectory(prefix="cgrm-bench-", ignore_cleanup_errors=True)
        self.agents: dict[str, str] = {}
        self.session: tuple[int, str] | None = None
        self.details = {"opencode": self.version, "own_instructions_found": [str(p.name) for p in self._others()]}

    @classmethod
    def models(cls) -> list[str]:
        done = _opencode(opencode_program(), "models")
        return [line.strip() for line in done.stdout.splitlines() if re.fullmatch(r"[^\s/]+/\S+", line.strip())]

    def _others(self) -> list[Path]:
        """Instructions of the person that OpenCode would add to both sides."""
        home = Path.home() / ".config" / "opencode"
        return [p for p in [home / "AGENTS.md", *(d / "AGENTS.md" for d in Path(self.folder.name).resolve().parents)] if p.exists()]

    def _agent(self, system: str) -> str:
        if system not in self.agents:
            self.agents[system] = f"bench{len(self.agents)}"
            if self.new:
                agents = {n: {"mode": "primary", "system": s, "permissions": [{"action": "*", "resource": "*", "effect": "deny"}]}
                          for s, n in self.agents.items()}
                config = {"agents": agents}
            else:
                config = {"agent": {n: {"mode": "primary", "prompt": s, "tools": {"*": False}, "permission": {"*": "deny"}}
                                    for s, n in self.agents.items()}}
            extra = json.loads(os.environ.get("CGRM_BENCH_OPENCODE_CONFIG") or "{}")
            path = Path(self.folder.name) / "opencode.json"
            path.write_text(json.dumps({"$schema": "https://opencode.ai/config.json", **extra, **config}), encoding="utf-8")
        return self.agents[system]

    def ask(self, system, messages, room, code=False):
        args = ["run", "--format", "json", "--agent", self._agent(system), "--model", self.model]
        if self.new:
            args.append("--standalone")
        if len(messages) == 1:
            args += ["--title", "CGRM benchmark"]
            if self.new:
                args.append("--archived")
            if messages[0].picture:
                copy = Path(self.folder.name) / "picture.png"
                shutil.copyfile(messages[0].picture, copy)
                args += ["--file", str(copy)]
        elif self.session and self.session[0] == id(messages):
            args += ["--session", self.session[1]]
        else:
            raise Failed("the OpenCode conversation was lost")
        try:
            done = _opencode(self.program, *args, text=messages[-1].text, cwd=self.folder.name, timeout=1800, room=room)
        except subprocess.TimeoutExpired:
            raise Failed("no answer in time", billed=True) from None
        text, tokens_in, tokens_out, cost, steps, session = "", 0, 0, 0.0, 0, None
        for line in done.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            part = event.get("part") or {}
            session = event.get("sessionID") or session
            if event.get("type") == "text":
                text += part.get("text") or ""
            elif event.get("type") == "step_finish":
                use = part.get("tokens") or {}
                cache = use.get("cache") or {}
                tokens_in += int(use.get("input") or 0) + int(cache.get("read") or 0) + int(cache.get("write") or 0)
                tokens_out += int(use.get("output") or 0) + int(use.get("reasoning") or 0)
                cost += float(part.get("cost") or 0)
                steps += 1
            elif event.get("type") == "tool_use":
                raise Failed(f"OpenCode used its own tool {part.get('tool')}, which this test does not allow", billed=True)
            elif event.get("type") == "error":
                raise _opencode_error(event.get("error") or {})
        if session:
            self.session = (id(messages), session)
        if not text and not steps:
            said = re.sub(r"\x1b\[[0-9;]*m", "", done.stderr).strip()[-300:]
            raise Failed(f"OpenCode gave no reply (exit {done.returncode}): {said}")
        # Some versions leave out the count of the last step.
        return Reply(text, tokens_in, tokens_out or max(1, len(text) // 4), cut=tokens_out > room, cost=cost)

    def close(self) -> None:
        self.folder.cleanup()


def _opencode_error(error: dict) -> Exception:
    data = error.get("data") or {}
    said = str(data.get("message") or error.get("message") or error.get("name") or "error")[:300]
    if re.search(r"free usage|usage limit|quota|billing|credit|unauthori|api key|not found|ProviderModelNotFound", said + str(error.get("name")), re.I):
        return Stop(said)
    return Wait(60) if re.search(r"rate.?limit|too many|overloaded", said, re.I) else Failed(said)


def opencode_program() -> str:
    found = os.environ.get("CGRM_BENCH_OPENCODE") or shutil.which("opencode")
    if not found:
        raise Stop("OpenCode is not on this computer's PATH.")
    return found


def _opencode(program: str, *args: str, text: str = "", cwd: str | None = None, timeout: float = 120, room: int | None = None):
    env = dict(os.environ)
    # A person's CLAUDE.md would be added to the instructions of both sides.
    env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"
    if cwd:
        env["PWD"] = cwd  # version 1 believes this one, and not the folder that it runs in
    if room:
        env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = str(room)
    return subprocess.run([program, *args], input=text, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd, timeout=timeout, env=env)
