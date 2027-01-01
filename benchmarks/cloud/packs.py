"""The six backpacks, each through its own program: what it tells a model and how a request reaches it."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAMS = Path(os.environ.get("CGRM_BENCH_PROGRAMS") or HERE / "programs")
TIME_LIMIT = 60
# Enough for every report here. A longer one would only fill the model's memory.
MAX_RESULT = 16_000
FIGURE_WIDTH = "760"


@dataclass
class Result:
    ok: bool
    text: str
    picture: str | None = None


def program(name: str) -> Path:
    for path in (PROGRAMS / f"{name}.exe", PROGRAMS / name):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} is not in {PROGRAMS}")


def call(name: str, *args: str, text: str | None = None) -> subprocess.CompletedProcess[str]:
    # Neither the key of a provider nor anything else of the environment is a backpack's business.
    env = {k: v for k, v in os.environ.items() if "KEY" not in k.upper() and "TOKEN" not in k.upper()}
    return subprocess.run([str(program(name)), *args], input=text, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=TIME_LIMIT, env=env, cwd=tempfile.gettempdir())


def compact(text: str) -> str:
    """Without the spaces that only help a person to read it."""
    try:
        text = json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        text = text.strip()
    return text if len(text) <= MAX_RESULT else text[:MAX_RESULT] + " ... (cut here: too long)"


def _cgrm_tools() -> str:
    """What `cgrm mcp` tells an agent about its two tools for calculations."""
    ask = '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n'
    tools = json.loads(call("cgrm", "mcp", text=ask).stdout.splitlines()[0])["result"]["tools"]
    said = {t["name"]: t["description"] for t in tools}
    return (f"- assert: {said['cgrm_assert']}\n  Example: " '{"op":"assert","s":"L","r":"v","o":145,"err":0.4,"unit":"cm"}\n'
            f"- eval: {said['cgrm_eval']}\n  Example: " '{"op":"eval","code":"2*pi*sqrt(L/g_0)"}')


def _instructions(pack: str) -> str:
    if pack == "cgrm":
        return "A request is a JSON array of commands, run in order. The commands are:\n" + _cgrm_tools()
    if pack == "figure":
        return ("A request is a JSON array of commands, run in order, that ends with one figure. The commands before it are:\n" + _cgrm_tools()
                + "\nThe figure:\n" + call("cgrm-figure", "guide").stdout.strip())
    if pack == "picture":
        return (HERE / "inverse.md").read_text(encoding="utf-8").strip()
    return call({"logic": "cgrm-logic", "audio": "cgrm-audio", "solid": "cgrm-3d"}[pack], "spec").stdout.strip()


NAMES = {"cgrm": "CGRM", "figure": "CGRM-Canvas", "logic": "CGRM-Logic", "audio": "CGRM-Audio", "solid": "CGRM-3D", "picture": "CGRM-Inverse"}
FILES = {"cgrm": "cgrm", "figure": "cgrm-figure", "logic": "cgrm-logic", "audio": "cgrm-audio", "solid": "cgrm-3d", "picture": "cgrm-inverse"}
_known: dict[str, str] = {}


def instructions(pack: str) -> str:
    if pack not in _known:
        _known[pack] = _instructions(pack)
        if len(_known[pack]) < 200:
            raise RuntimeError(f"{NAMES[pack]} did not give its instructions.")
    return _known[pack]


def fingerprints() -> dict[str, str]:
    """SHA-256 of each program, so that a result says exactly what it was measured with."""
    return {name: hashlib.sha256(program(name).read_bytes()).hexdigest() for name in FILES.values()}


def _seen(report: str) -> str:
    """The report of a picture without the lists of waves and curves, which are for other programs."""
    data = json.loads(report)
    data.pop("fft2d", None)
    data.pop("sdf_fit", None)
    data.get("semantic", {}).pop("contours", None)
    return json.dumps(data)


def run(pack: str, request: str, picture: Path | None = None) -> Result:
    """Runs one request exactly as the model wrote it."""
    try:
        if pack == "cgrm":
            done = call("cgrm", "exec", request)
            # It ends well also when a command was refused, and says so inside.
            if done.returncode == 0:
                said = json.loads(done.stdout)
                return Result(all(c.get("ok") for c in (said if isinstance(said, list) else [said])), compact(done.stdout))
        elif pack == "logic":
            done = call("cgrm-logic", "solve", "--stdin", text=request)
        elif pack == "audio":
            done = call("cgrm-audio", "render", "--stdin", text=request)
        elif pack == "solid":
            done = call("cgrm-3d", "build", "--stdin", text=request)
        elif pack == "picture":
            done = call("cgrm-inverse", "analyze", "--in", str(picture))
            if done.returncode == 0:
                return Result(True, compact(_seen(done.stdout)))
        else:
            with tempfile.TemporaryDirectory() as folder:
                svg = Path(folder) / "figure.svg"
                done = call("cgrm-figure", "-", "-o", str(svg), "-w", FIGURE_WIDTH, text=request)
                if done.returncode == 0:
                    return Result(True, compact(done.stdout), svg.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        return Result(False, f"The program did not finish in {TIME_LIMIT} seconds.")
    except (OSError, ValueError) as e:
        # Windows can't pass a very long command or one with a null character.
        return Result(False, f"The request could not be run: {type(e).__name__}.")
    text = done.stdout.strip() or done.stderr.strip()
    return Result(done.returncode == 0, compact(text) or "The program gave no result.")
