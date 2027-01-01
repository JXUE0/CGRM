"""The same questions to the same model, alone and with a CGRM backpack.

    python run.py                     asks what it needs, step by step
    python run.py --provider ollama --model qwen3:8b --yes
    python run.py --help

What keeps it fair:
  * Both sides get the same question, the same settings and the same number of tokens to write, every call of a question included.
  * One reader (grade.py) grades both from the last line of the reply, and it doesn't know which side it reads.
  * The right answers were worked out in Python (source/), and not by the engines.
  * A reply that ran out of tokens is "cut off", and a call that failed is an "error". Neither counts as wrong.
  * Every word of both sides is saved in answers.jsonl.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import locale
import os
import re
import sys
import time
import zipfile
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packs  # noqa: E402
import report  # noqa: E402
from grade import grade, svg_in  # noqa: E402
from providers import Failed, Gemini, KeepsThinking, Message, Ollama, OpenAIStyle, OpenCode, Provider, Reply, Stop, Thinks, TooSmall, Unusable, WAYS, Wait  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("CGRM_BENCH_RESULTS") or HERE / "results")
KEY_FILE = HERE / "gemini-key.txt"
BUDGET = 16384
BUDGET_QUIET = 4096  # without thinking, a good answer is short and a bad one should not take minutes
REQUESTS = 5
TRIAL = 6
RETRIES = 4
PAUSE = float(os.environ.get("CGRM_BENCH_PAUSE", "1"))  # the rehearsal shortens the waits

ENDING = (
    'End with one line that starts with "ANSWER:" and has only the answer: a number, with a point for its decimals and at least 5 significant '
    "digits; or yes or no; or the names that were asked for, separated by commas; or the hexadecimal digits."
)
ALONE = "Solve the problem. Take the room you need and check your work before you answer."
DRAW = (
    "Write the drawing in your reply as one complete SVG picture, from <svg> to </svg>. Draw each reading as its own <circle>, and each line, curve "
    "and error bar as its own <line>, <polyline> or <path>."
)
WITH = """\
Solve the problem. Take the room you need and check your work before you answer. You have {name}, a program that calculates exactly what it is asked. \
To use it, write one request between <cgrm> and </cgrm> and end your message there. You will get its result, and then you can send another request, \
up to {most} in all. If it refuses a request, it says why: correct it and send it whole again. Check that the result answers the problem that was asked.

What {name} takes, in its own words (its result is for you, so what is said below about writing only JSON is about the request, and not about your answer):
---
{instructions}
---"""
DRAWN = "The drawing of your last request that worked counts as your drawing, so you don't need to write a picture."
CODE = "Solve the problem. Take the room you need and check your work before you answer. You can run Python code."
SIDES = {"alone": "alone", "with": "with the backpack", "code": "with its own code tool"}

LANG = "en"


def tr(en: str, es: str) -> str:
    return es if LANG == "es" else en


class Limit(Exception):
    """The next call could go over the money that the person allowed."""


class Secrets:
    """Takes a key out of anything that is going to be written or shown."""

    def __init__(self) -> None:
        self.known: list[str] = []

    def add(self, key: str) -> None:
        if len(key) >= 8:
            self.known.append(key)

    def clean(self, text: str) -> str:
        for key in self.known:
            text = text.replace(key, "[KEY]")
        return text


SECRETS = Secrets()


def show(text: str = "") -> None:
    print(SECRETS.clean(text), flush=True)


def price_of(model: str) -> tuple[float, float] | None:
    """Dollars per token in and out, today. The new price of a day starts at midnight UTC, which is never later than Google's."""
    known = json.loads((HERE / "prices.json").read_text(encoding="utf-8"))["models"].get(model)
    if not known:
        return None
    today = datetime.now(timezone.utc).date().isoformat()
    row = next(r for r in known if today <= r.get("until", "9999"))
    return row["input"] / 1e6, row["output"] / 1e6


class Meter:
    """What has been spent, and whether the next call fits in what is left."""

    def __init__(self, price: tuple[float, float] | None, limit: float | None, spent: float) -> None:
        self.price, self.limit, self.spent = price, limit, spent

    def worst(self, characters: int, room: int) -> float:
        # Three characters for a token is more tokens than text has, so the real cost is lower. A picture is about 1,100.
        return 0.0 if not self.price else (characters / 3 + 1200) * self.price[0] + room * self.price[1]

    def allow(self, characters: int, room: int) -> None:
        if self.limit is not None and self.spent + self.worst(characters, room) > self.limit:
            raise Limit

    def add(self, reply: Reply) -> float:
        cost = reply.cost if reply.cost is not None else self.price[0] * reply.tokens_in + self.price[1] * reply.tokens_out if self.price else 0.0
        self.spent += cost
        return cost


class Talk:
    """One question to one side, inside its limit of tokens."""

    def __init__(self, provider: Provider, meter: Meter, budget: int) -> None:
        self.provider, self.meter, self.budget = provider, meter, budget
        self.used_in = self.used_out = 0
        self.cost, self.seconds, self.cut = 0.0, 0.0, False
        self.script: list[dict[str, Any]] = []
        self.faults: list[str] = []

    def count(self, reply: Reply) -> None:
        self.used_in += reply.tokens_in
        self.used_out += reply.tokens_out
        self.cost += self.meter.add(reply)

    def ask(self, system: str, messages: list[Message], code: bool = False) -> str:
        """Tries again when the server fails. Only what the model wrote counts against its limit."""
        waits = 0
        size = len(system) + sum(len(m.text) for m in messages)
        attempt = 0
        while True:
            room = self.budget - self.used_out
            if room < 16:
                self.cut = True
                return ""
            self.meter.allow(size, room)
            start = time.perf_counter()
            try:
                reply = self.provider.ask(system, messages, room, code)
                break
            except Wait as w:
                waits += 1
                if waits > 8:
                    raise Stop("the server keeps asking to wait") from None
                show(tr(f"    The server asks to wait {w.seconds:.0f} s.", f"    El servidor pide esperar {w.seconds:.0f} s."))
                time.sleep(w.seconds * PAUSE)
            except Failed as e:
                attempt += 1
                self.faults.append(SECRETS.clean(str(e)))
                if isinstance(e, (TooSmall, Thinks)):
                    raise  # it would end in the same place
                if isinstance(e, Unusable):
                    self.count(e.reply)
                elif e.billed:
                    # Nobody knows whether it was charged, so it counts as if it had been, in full.
                    lost = self.meter.worst(size, room)
                    self.meter.spent += lost
                    self.cost += lost
                if attempt >= RETRIES:
                    raise
                time.sleep(2**attempt * PAUSE)
        self.seconds += time.perf_counter() - start
        self.count(reply)
        # A program that doesn't keep the limit by itself is held to it here.
        self.cut = reply.cut or self.used_out > self.budget
        messages.append(Message("model", reply.text, raw=reply.raw))
        self.script.append({"model": reply.text, **({"thinking": reply.thinking} if reply.thinking else {}), "tokens_in": reply.tokens_in,
                            "tokens_out": reply.tokens_out})
        return reply.text


_REQUEST = re.compile(r"<cgrm>(.*?)(?:</cgrm>|\Z)", re.S | re.I)


def request_in(text: str) -> str | None:
    found = _REQUEST.search(text)
    if not found:
        return None
    body = found[1].strip()
    fence = re.fullmatch(r"```\w*\s*(.*?)\s*```", body, re.S)
    return fence[1] if fence else body


def solve(q: dict[str, Any], side: str, talk: Talk) -> tuple[str, str | None]:
    """The last reply and the drawing."""
    picture = HERE / "pictures" / q["picture"] if q.get("picture") else None
    draws = q["kind"] == "figure"
    messages = [Message("user", q["text"], picture)]
    if side != "with":
        start = CODE if side == "code" else ALONE
        text = talk.ask("\n\n".join([start, *([DRAW] if draws else []), ENDING]), messages, code=side == "code")
        return text, svg_in(text)

    pack = q["pack"]
    system = "\n\n".join([WITH.format(name=packs.NAMES[pack], most=REQUESTS, instructions=packs.instructions(pack)), *([DRAWN] if draws else []), ENDING])
    drawing, runs = None, 0
    while True:
        text = talk.ask(system, messages)
        request = request_in(text)
        if request is None or talk.cut or runs >= REQUESTS:
            return text, drawing or svg_in(text)
        runs += 1
        result = packs.run(pack, request, picture)
        drawing = result.picture or drawing
        left = REQUESTS - runs
        note = f"\n\nRequests left: {left}." if left else "\n\nNo requests are left. Write your answer now."
        messages.append(Message("user", f"Result of {packs.NAMES[pack]}:\n{result.text}{note}"))
        talk.script.append({"request": request, "ok": result.ok, "result": result.text})


def measure(q: dict[str, Any], side: str, provider: Provider, meter: Meter, budget: int, folder: Path) -> dict[str, Any]:
    """Asks, grades and writes one line. The line is written also when the run stops in the middle, so that its cost is not lost."""
    talk = Talk(provider, meter, budget)
    row: dict[str, Any] = {"id": q["id"], "side": side, "verdict": "error", "read": None, "remark": ""}
    end: BaseException | None = None
    try:
        text, drawing = solve(q, side, talk)
        verdict, row["read"], row["remark"] = grade(q, text, drawing)
        row["verdict"] = "cut off" if talk.cut and verdict != "right" else verdict
        if drawing:
            name = f"{q['id']}-{side}.svg"
            (folder / name).write_text(SECRETS.clean(drawing), encoding="utf-8")
            row["drawing"] = name
    except Failed as e:
        row["remark"] = str(e)
    except (Stop, Limit, KeyboardInterrupt) as e:
        row["remark"] = "stopped"
        end = e
    row.update(tokens_in=talk.used_in, tokens_out=talk.used_out, cost=round(talk.cost, 6), seconds=round(talk.seconds, 1), faults=talk.faults,
               talk=talk.script)
    if end is None or talk.cost or talk.script:
        with (folder / "answers.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(SECRETS.clean(json.dumps(row, ensure_ascii=False)) + "\n")
    if end:
        raise end
    return row


def rows_of(folder: Path) -> list[dict[str, Any]]:
    """What is done. A line that a power cut left in half is skipped, and its question is asked again."""
    path = folder / "answers.jsonl"
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        with path.open("a", encoding="utf-8") as fh:
            fh.write("\n")
    out = []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def load(only: list[str] | None = None) -> list[dict[str, Any]]:
    """One of each backpack at a time, so that a run that stops early has asked about all of them."""
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]
    groups = [[q for q in questions if q["pack"] == p] for p in packs.NAMES]
    mixed = [q for turn in range(max(map(len, groups))) for g in groups for q in g[turn:turn + 1]]
    return [q for q in mixed if not only or q["pack"] in only or q["id"] in only]


def plan(questions: list[dict], sides: list[str], provider: Provider) -> list[tuple[dict, str]]:
    """The side that goes first changes from one question to the next. A model that can't see is only asked about pictures with the backpack."""
    out = []
    for n, q in enumerate(questions):
        order = sides if n // len(packs.NAMES) % 2 == 0 else sides[::-1]
        out += [(q, s) for s in order if s == "with" or provider.sees or not q.get("picture")]
    return out


# Guesses for the first estimate, made before any run. After the trial the program uses what it measured.
GUESS = {"alone": (400, 6000), "with": (9000, 3500), "code": (5000, 6500)}


def forecast(todo: list[tuple[dict, str]], rows: list[dict], price: tuple[float, float], budget: int) -> tuple[float, float]:
    """Likely cost and highest possible cost of what is left."""
    likely = most = 0.0
    seen = {s: [r for r in rows if r["side"] == s and r["verdict"] != "error"] for s in SIDES}
    for q, side in todo:
        done = seen[side]
        if len(done) >= 3:
            likely += sum(price[0] * r["tokens_in"] + price[1] * r["tokens_out"] for r in done) / len(done)
        else:
            likely += price[0] * GUESS[side][0] + price[1] * GUESS[side][1]
        # At most every call reads the instructions and all that was written and answered before it.
        size = 2500 + len(q["text"]) / 3
        calls = REQUESTS + 1 if side == "with" else 1
        if side == "with":
            size += len(packs.instructions(q["pack"])) / 3 + budget / 2 + packs.MAX_RESULT / 3 * REQUESTS / 2
        most += price[1] * budget + price[0] * size * calls
    return likely, most


def time_left(todo: list[tuple[dict, str]], rows: list[dict]) -> str:
    """At the pace of what is done, side by side."""
    pace = {s: [r["seconds"] for r in rows if r["side"] == s and r["verdict"] != "error"] for s in SIDES}
    known = [x for v in pace.values() for x in v] or [0.0]
    mean = {s: sum(v) / len(v) if v else sum(known) / len(known) for s, v in pace.items()}
    minutes = round(sum(mean[s] for _, s in todo) / 60)
    return f"{minutes // 60} h {minutes % 60:02} min"


def ask_line(text: str) -> str:
    try:
        return input(text).strip()
    except EOFError:
        return ""


def choose(title: str, options: list[str]) -> int:
    show(title)
    for n, option in enumerate(options, 1):
        show(f"  {n}. {option}")
    while True:
        said = ask_line("> ")
        if said.isdigit() and 1 <= int(said) <= len(options):
            return int(said) - 1
        near = [i for i, o in enumerate(options) if said and said.lower() in o.lower()]
        if len(near) == 1:
            return near[0]
        show(tr("Write the number of one of them.", "Escribe el número de una de ellas."))


def pick_model(models: list[str], first: str | None = None) -> str:
    if not models:
        raise Stop(tr("There are no models.", "No hay ningún modelo."))
    models = sorted(models, key=lambda m: (m != first, m))
    while len(models) > 40:
        said = ask_line(tr(f"There are {len(models)} models. Write part of a name (for example free): ",
                           f"Hay {len(models)} modelos. Escribe parte del nombre (por ejemplo free): ")).lower()
        near = [m for m in models if said in m.lower()]
        if near:
            models = near
        if said == "":
            break
    return models[choose(tr("Which model?", "¿Qué modelo?"), models)].split("  [")[0]


def gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8-sig").strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass(tr("Paste your Gemini key (right click) and press Enter. It is not shown and it is not saved: ",
                                 "Pega tu clave de Gemini (clic derecho) y pulsa Enter. No se ve ni se guarda: ")).strip()
    # Some windows add an invisible character when a key is pasted.
    key = re.sub(r"[^\x21-\x7e]", "", key)
    if not key:
        raise Stop(tr("No key. Set GEMINI_API_KEY or write it in gemini-key.txt.", "Falta la clave. Ponla en GEMINI_API_KEY o en gemini-key.txt."))
    SECRETS.add(key)
    return key


def make_provider(args: argparse.Namespace) -> Provider:
    if not args.provider:
        names = ["ollama", "gemini", "opencode", "url"]
        args.provider = names[choose(tr("Where is the model?", "¿Dónde está el modelo?"), [
            tr("Ollama, on this computer (free)", "Ollama, en este ordenador (gratis)"),
            tr("Gemini, with your key (costs money unless your key is a free one)", "Gemini, con tu clave (cuesta dinero, salvo que la clave sea gratuita)"),
            tr("OpenCode (some models are free)", "OpenCode (algunos modelos son gratis)"),
            tr("Atomic Chat, LM Studio or another program with a local server (free)", "Atomic Chat, LM Studio u otro programa con servidor local (gratis)")])]
        if args.provider == "url" and not args.url:
            args.url = ask_line(tr(f"Address of the server [{OpenAIStyle.here}]: ", f"Dirección del servidor [{OpenAIStyle.here}]: ")) or OpenAIStyle.here
            here = [m for m, local in OpenAIStyle.models(args.url).items() if local]
            if not here and not args.model:
                raise Stop(tr("The program has no model of this computer running. Open it, load the model in it and start again.",
                              "El programa no tiene ningún modelo de este ordenador en marcha. Ábrelo, carga en él el modelo y vuelve a empezar."))
            if len(here) == 1 and not args.model:
                show(tr("Model: ", "Modelo: ") + here[0])
            args.model = args.model or (here[0] if len(here) == 1 else pick_model(here))
            args.sees = args.sees or ask_line(tr("Can this model see pictures? If you don't know, press Enter. [y/N] ",
                                                 "¿Este modelo ve imágenes? Si no lo sabes, pulsa Enter. [s/N] ")).lower() in ("y", "yes", "s", "si", "sí")
    if args.provider == "gemini":
        key = gemini_key()
        models = Gemini.models(key)
        if args.model and args.model not in models:
            raise Stop(f"{args.model}: " + tr("your key does not offer that model.", "tu clave no ofrece ese modelo."))
        return Gemini(args.model or pick_model([m for m in models if price_of(m)] or models, "gemini-3.8-flash"), key, args.thinking)
    if args.provider == "ollama":
        return Ollama(args.model or pick_model(Ollama.models()))
    if args.provider == "opencode":
        return OpenCode(args.model or pick_model(OpenCode.models()))
    if not args.url or not args.model:
        raise Stop("--provider url needs --url and --model")
    key = os.environ.get("CGRM_BENCH_KEY", "").strip()
    SECRETS.add(key)
    provider = OpenAIStyle(args.model, args.url, key, args.sees)
    if provider.local and not key and OpenAIStyle.models(args.url).get(args.model) is False:
        raise Stop(f"{args.model}: " + tr("this model runs in the cloud and not on this computer, so it could cost money. Choose one that is loaded here.",
                                          "este modelo está en la nube y no en este ordenador, así que podría costar dinero. Elige uno que esté cargado aquí."))
    return provider


def hush(provider: Provider, args: argparse.Namespace) -> None:
    """A model of this computer answers without thinking, on both sides. A small one can think until its tokens run out and say nothing."""
    local = provider.name == "ollama" or getattr(provider, "local", False)
    if not local:
        args.budget = args.budget or BUDGET
        return
    if args.think:
        provider.details["thinking"] = "on, as the server has it"
        args.budget = args.budget or BUDGET
        return
    show(tr("I check that the model answers without thinking...", "Compruebo que el modelo contesta sin razonar..."))
    start = time.perf_counter()
    provider.stop_thinking(["think"] if provider.name == "ollama" else list(WAYS))
    args.budget = args.budget or BUDGET_QUIET
    show(tr(f"It does ({time.perf_counter() - start:.0f} s). It will not think on either side.", f"Lo hace ({time.perf_counter() - start:.0f} s). No razonará en ninguno de los dos lados."))


def keeps_thinking(e: KeepsThinking, provider: Provider | None) -> str:
    tried = "\n".join(f"  - {SECRETS.clean(x)}" for x in e.seen)
    tried = tried.replace("it went on thinking", tr("it went on thinking", "siguió razonando"))
    if any("reasoning controls" in x for x in e.seen):
        what = tr("The Foundry Local engine of Atomic Chat is too old for this model. In Atomic Chat, go to Settings > Model Providers > Foundry Local, "
                  "press Update, load the model again and start again.",
                  "El motor Foundry Local de Atomic Chat es demasiado antiguo para este modelo. En Atomic Chat, ve a Configuración > Proveedores de modelos > "
                  "Foundry Local, pulsa Update, vuelve a cargar el modelo y empieza otra vez.")
    elif provider and provider.name == "ollama":
        what = tr("Choose another model, or measure this one while it thinks, which takes hours: START.bat --think",
                  "Elige otro modelo, o mide este razonando, que tarda horas: START.bat --think")
    else:
        what = tr("In Atomic Chat, load the llama.cpp (GGUF) version of the model, set Reasoning Budget to 0 in Settings > Model Providers > Llama.cpp, and "
                  "start again. To measure it while it thinks, which takes hours: START.bat --think",
                  "En Atomic Chat, carga la versión llama.cpp (GGUF) del modelo, pon Reasoning Budget a 0 en Configuración > Proveedores de modelos > "
                  "Llama.cpp, y empieza otra vez. Para medirlo razonando, que tarda horas: START.bat --think")
    return tr("The model goes on thinking, so I have not started. I tried:", "El modelo sigue razonando, así que no he empezado. He probado:") + f"\n{tried}\n{what}"


def settings_of(provider: Provider, args: argparse.Namespace) -> dict[str, Any]:
    source = [HERE / n for n in ("run.py", "grade.py", "figures.py", "packs.py", "providers.py", "inverse.md")] + [HERE.parent / "grading.py"]
    return {"provider": provider.name, "model": provider.model, "details": provider.details, "tokens_per_question": args.budget, "requests": REQUESTS,
            "sides": args.sides, "questions_sha256": hashlib.sha256((HERE / "questions.json").read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in source)).hexdigest(),
            "programs_sha256": packs.fingerprints()}


def folder_for(settings: dict[str, Any], fresh: bool) -> Path:
    """The folder of an earlier run with exactly the same settings, to go on with it, or a new one. A side can be added to an earlier run."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not fresh:
        for path in sorted(RESULTS.glob("*/run.json"), reverse=True):
            run = json.loads(path.read_text(encoding="utf-8"))
            old = run["settings"]
            if {**old, "sides": 0} == {**settings, "sides": 0}:
                old["sides"] = [s for s in SIDES if s in old["sides"] + settings["sides"]]
                path.write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
                return path.parent
    name = re.sub(r"[^A-Za-z0-9.]+", "-", f"{settings['provider']}-{settings['model']}{'-no-thinking' if settings['details'].get('thinking') == 'off' else ''}").strip("-")
    start = f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    folder = next(p for n in range(1, 100) if not (p := RESULTS / (start if n == 1 else f"{start}-{n}")).exists())
    folder.mkdir()
    build = HERE / "build.json"
    run = {"settings": settings, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "built_from": json.loads(build.read_text(encoding="utf-8")) if build.exists() else None}
    (folder / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    return folder


def pack_up(folder: Path) -> Path:
    """One file to hand back. It refuses to exist with a key inside."""
    target = folder.parent / f"{folder.name}.zip"
    files = [p for p in sorted(folder.iterdir()) if p.is_file()]
    for p in files:
        text = p.read_text(encoding="utf-8")
        if SECRETS.clean(text) != text:
            raise RuntimeError(f"{p.name} holds the key. Nothing was packed.")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"{folder.name}/{p.name}")
    return target


def left_to_do(steps: list[tuple[dict, str]], rows: list[dict]) -> list[tuple[dict, str]]:
    done = {(r["id"], r["side"]) for r in rows if r["verdict"] != "error"}
    return [(q, s) for q, s in steps if (q["id"], s) not in done]


def go(todo: list[tuple[dict, str]], provider: Provider, meter: Meter, args: argparse.Namespace, folder: Path, done: int) -> Iterator[dict]:
    total, broken = done + len(todo), 0
    for n, (q, side) in enumerate(todo, done + 1):
        row = measure(q, side, provider, meter, args.budget, folder)
        label = {"right": tr("right", "bien"), "wrong": tr("wrong", "mal"), "cut off": tr("cut off", "cortada"), "unreadable": tr("unreadable", "ilegible"),
                 "error": tr("error", "error")}[row["verdict"]]
        where = {"alone": tr("alone", "solo"), "with": tr("with backpack", "con mochila"), "code": tr("own code", "su código")}[side]
        money = f"  {meter.spent:.3f} $" if meter.price or meter.spent else ""
        show(f"{n:>4}/{total}  {q['id']:<26} {where:<14} {label:<9} {row['seconds']:>5.0f} s{money}")
        if row["verdict"] == "error":
            show(f"          {row['remark']}")
        yield row
        broken = broken + 1 if row["verdict"] == "error" else 0
        if broken == 4:
            raise Stop(row["remark"])


def money_limit(args: argparse.Namespace, provider: Provider, price: tuple[float, float] | None, todo: list, rows: list) -> float | None:
    """Shows the cost before anything is spent, and asks how much may be spent."""
    spent = sum(r["cost"] for r in rows)
    if price:
        likely, most = forecast(todo, rows, price, args.budget)
        guess = tr(" (a guess until the trial)", " (una suposición hasta la prueba corta)") if len(rows) < TRIAL else ""
        show(tr(f"Likely cost: {likely:.2f} ${guess}. The most it could cost: {most:.2f} $. Spent so far: {spent:.2f} $.",
                f"Coste probable: {likely:.2f} ${guess}. Lo máximo que podría costar: {most:.2f} $. Gastado hasta ahora: {spent:.2f} $."))
        if provider.name == "gemini":
            show(tr("These are the prices of a paid key. A free key pays nothing, but Google may use its questions and answers and people may read them.",
                    "Son los precios de una clave de pago. Una gratuita no paga, pero Google puede usar sus preguntas y respuestas, y puede leerlas una persona."))
    elif provider.pays:
        show(tr("I don't know the price of this model. The run stops when the cost that the program reports reaches your limit.",
                "No sé el precio de este modelo. La prueba se para cuando el coste que comunica el programa llega a tu límite."))
    if not provider.pays:
        return None
    if args.limit is not None:
        return args.limit
    suggested = max(1.0, round(spent + 1.5 * likely + 0.5)) if price else 1.0
    said = ask_line(tr(f"Most that you allow to spend, in dollars [{suggested:.0f}]: ", f"Máximo que permites gastar, en dólares [{suggested:.0f}]: "))
    try:
        return float(said.replace(",", ".").strip(" $")) if said else suggested
    except ValueError:
        raise Stop(tr("That is not an amount.", "Eso no es una cantidad.")) from None


def estimate(budget: int) -> None:
    """The cost of a whole run with each model of prices.json, before any call. It needs no key."""
    questions = load()
    for model, rows in json.loads((HERE / "prices.json").read_text(encoding="utf-8"))["models"].items():
        # The price that lasts, and not one that is about to end.
        price = rows[-1]["input"] / 1e6, rows[-1]["output"] / 1e6
        seeing = argparse.Namespace(sees=True)
        for sides in (["alone", "with"], ["alone", "with", "code"]):
            likely, most = forecast(plan(questions, sides, seeing), [], price, budget)
            show(f"{model:<24} {'+'.join(sides):<16} likely {likely:6.2f} $   at most {most:6.2f} $")


def agreed(args: argparse.Namespace, text: str) -> bool:
    return args.yes or ask_line(text).lower() in ("y", "yes", "s", "si", "sí")


def main(argv: list[str] | None = None) -> int:
    global LANG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["gemini", "ollama", "opencode", "url"])
    ap.add_argument("--model")
    ap.add_argument("--url", help="address of an OpenAI-style server, for --provider url. Its key goes in CGRM_BENCH_KEY")
    ap.add_argument("--sees", action="store_true", help="the model of --url takes pictures")
    ap.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"), help="dollars per million tokens, for a model that is not in prices.json")
    ap.add_argument("--limit", type=float, help="most dollars to spend, those of earlier parts of this run included")
    ap.add_argument("--budget", type=int, help=f"tokens that each side can write per question ({BUDGET}, or {BUDGET_QUIET} without thinking)")
    ap.add_argument("--think", action="store_true", help="let a model of this computer think before it answers. It can take hours")
    ap.add_argument("--thinking", choices=["low", "medium", "high"], default="medium", help="for Gemini, the same on every side")
    ap.add_argument("--code", action="store_true", help="a third side: Gemini alone with its own code tool")
    ap.add_argument("--estimate", action="store_true", help="only show what a run would cost with each model of prices.json")
    ap.add_argument("--only", help="names of backpacks or questions, with commas")
    ap.add_argument("--fresh", action="store_true", help="start again instead of going on with an earlier run")
    ap.add_argument("--no-trial", action="store_true", help="don't stop after the first questions")
    ap.add_argument("--yes", action="store_true", help="don't ask anything")
    ap.add_argument("--lang", choices=["en", "es"])
    args = ap.parse_args(argv)
    LANG = args.lang or ("es" if (os.environ.get("LANG") or locale.getlocale()[0] or "").lower().startswith(("es", "spanish")) else "en")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.estimate:
        estimate(args.budget or BUDGET)
        return 0
    interactive = not args.provider and not args.yes
    provider: Provider | None = None
    folder: Path | None = None
    ended = ""
    try:
        packs.fingerprints()
        provider = make_provider(args)
        hush(provider, args)
        if interactive and provider.name == "gemini" and not args.code:
            args.code = agreed(args, tr("Also measure Gemini with its own code tool, as a third side? It adds about half of the cost. [y/N] ",
                                        "¿Medir también Gemini con su propia herramienta de código, como tercer lado? Añade cerca de la mitad del coste. [s/N] "))
        if args.code and provider.name != "gemini":
            raise Stop("--code is only for Gemini")
        args.sides = ["alone", "with"] + (["code"] if args.code else [])
        settings = settings_of(provider, args)
        folder = folder_for(settings, args.fresh)
        steps = plan(load(args.only.split(",") if args.only else None), args.sides, provider)
        rows = rows_of(folder)
        todo = left_to_do(steps, rows)
        price = (args.price[0] / 1e6, args.price[1] / 1e6) if args.price else price_of(provider.model) if provider.name == "gemini" else None
        if provider.name == "gemini" and not price:
            raise Stop(tr("I don't know the price of that model. Give it with --price IN OUT.", "No sé el precio de ese modelo. Dalo con --price ENTRADA SALIDA."))
        show()
        show(f"{provider.model}: " + tr(f"{len(steps)} answers, {len(todo)} left.", f"{len(steps)} respuestas, faltan {len(todo)}."))
        if rows:
            show(tr("Going on with the run of ", "Sigo con la prueba de ") + folder.name + ".")
        if not provider.sees:
            show(tr("This model can't see pictures: those questions are asked only with the backpack.",
                    "Este modelo no ve imágenes: esas preguntas se hacen solo con la mochila."))
        if provider.details.get("own_instructions_found"):
            show(tr("You have an AGENTS.md that OpenCode adds to both sides. For a clean test, move it away first.",
                    "Tienes un AGENTS.md que OpenCode añade a los dos lados. Para una prueba limpia, quítalo antes."))
        if todo:
            limit = money_limit(args, provider, price, todo, rows)
            meter = Meter(price, limit, sum(r["cost"] for r in rows))
            first = 0 if args.no_trial or len(rows) >= TRIAL * len(args.sides) else min(len(todo), TRIAL * len(args.sides))
            text = tr(f"Start with a trial of {first} answers? [y/N] ", f"¿Empiezo con una prueba corta de {first} respuestas? [s/N] ") if first else tr("Start? [y/N] ", "¿Empiezo? [s/N] ")
            if not agreed(args, text):
                return 0
            if first:
                rows += go(todo[:first], provider, meter, args, folder, len(steps) - len(todo))
                todo = left_to_do(steps, rows)
                if todo:
                    show()
                    if price:
                        likely, most = forecast(todo, rows, price, args.budget)
                        show(tr(f"The trial has cost {meter.spent:.3f} $. At that rate the rest costs {likely:.2f} $. Your limit is {limit:.2f} $.",
                                f"La prueba corta ha costado {meter.spent:.3f} $. A ese ritmo, el resto cuesta {likely:.2f} $. Tu límite es {limit:.2f} $."))
                    show(tr(f"The {len(todo)} that are left take about {time_left(todo, rows)}. You can stop with Ctrl+C at any moment and go on another day.",
                            f"Las {len(todo)} que faltan tardan unas {time_left(todo, rows)}. Puedes parar con Ctrl+C cuando quieras y seguir otro día."))
                    short = sum(r["verdict"] == "cut off" for r in rows)
                    if short:
                        show(tr(f"{short} of {len(rows)} answers ran out of their {args.budget} tokens. They are not counted as wrong, but those questions compare nothing.",
                                f"{short} de {len(rows)} respuestas agotaron sus {args.budget} tokens. No cuentan como mal, pero esas preguntas no comparan nada."))
                    if not agreed(args, tr(f"Go on with the {len(todo)} that are left? [y/N] ", f"¿Sigo con las {len(todo)} que faltan? [s/N] ")):
                        todo = []
            rows += go(todo, provider, meter, args, folder, len(steps) - len(todo))
    except KeepsThinking as e:
        ended = keeps_thinking(e, provider)
    except Limit:
        ended = tr("Stopped at your spending limit. Start again with a higher one to go on from here.",
                   "Parada en tu límite de gasto. Vuelve a lanzarla con uno más alto para seguir desde aquí.")
    except Stop as e:
        ended = tr("Stopped: ", "Parada: ") + str(e) + (tr("\nStart it again later and it goes on from here.", "\nVuelve a lanzarla más tarde y sigue desde aquí.") if folder else "")
    except KeyboardInterrupt:
        ended = tr("Stopped. Start it again and it goes on from here.", "Parada. Vuelve a lanzarla y sigue desde aquí.")
    except FileNotFoundError as e:
        ended = tr("A program of the backpacks is missing: ", "Falta un programa de las mochilas: ") + str(e)
    except (Failed, Wait) as e:
        ended = tr("There is no connection with the model: ", "No hay conexión con el modelo: ") + str(e)
    finally:
        if provider:
            provider.close()

    show()
    if folder and rows_of(folder):
        text = report.write(folder, load(), LANG)
        show(text)
        show()
        show(tr("Everything is in this file, ready to hand back:", "Todo está en este archivo, listo para enviarlo:"))
        show(f"  {pack_up(folder)}")
    if ended:
        show()
        show(ended)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
