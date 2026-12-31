"""Check a built cgrm program from the outside, the way a user runs it.

    python scripts/check_release.py path/to/cgrm.exe

Uses only the standard library. It runs `exec` and `mcp` with real cases and exits with an error if
one fails. Engine tests are in `tests/` and `cgrm-rs/tests/`; this looks for what
only shows in the finished program, such as a missing DLL or a smaller stack on Windows.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def close(got, want, rel=1e-12):
    return isinstance(got, (int, float)) and math.isclose(got, want, rel_tol=rel, abs_tol=0.0)


def need(condition, detail):
    if not condition:
        raise AssertionError(detail)


def declare(name, value, **extra):
    return {"op": "assert", "s": name, "r": "value", "o": value, **extra}


def evaluate(code, **extra):
    return {"op": "eval", "code": code, **extra}


class Program:
    def __init__(self, path):
        self.path = str(Path(path).resolve())

    def exec(self, *commands):
        """Run the commands in one call and return the last result."""
        return self.run(commands)[-1]

    def run(self, commands):
        """Run the commands in one call and return every result."""
        run = subprocess.run([self.path, "exec", json.dumps(list(commands), ensure_ascii=False)], capture_output=True, timeout=60)
        need(run.returncode == 0, f"exit code {run.returncode}: {run.stderr.decode('utf-8', 'replace')}")
        return json.loads(run.stdout.decode("utf-8"))


def source_version():
    """The version, after checking that every file that names it agrees."""
    found = {
        "pyproject.toml": r'^version = "(.+?)"',
        "cgrm-rs/Cargo.toml": r'^version = "(.+?)"',
        "cgrm-rs/Cargo.lock": r'^name = "cgrm"\nversion = "(.+?)"',
        "src/cgrm/__init__.py": r'^__version__ = "(.+?)"',
        "skills/cgrm-verifier/SKILL.md": r"cgrm-v([\d.]+)-windows-x86_64\.zip",
        "README.md": r"releases/tag/v([\d.]+)\)",
        "CHANGELOG.md": r"^## \[(\d.+?)\]",
    }
    versions = {}
    for name, pattern in found.items():
        match = re.search(pattern, (ROOT / name).read_text(encoding="utf-8"), re.M)
        versions[name] = match.group(1) if match else None
    need(len(set(versions.values())) == 1, f"versions differ: {versions}")
    return versions["pyproject.toml"]


# --- Calculations ---------------------------------------------------------------------------------

def case_sensitive_names(p):
    res = p.exec(declare("M", 5.972e24, unit="kg"), declare("m", 70, unit="kg"), declare("R", 6.371e6, unit="m"),
                 evaluate("G_grav * M * m / R**2"))
    need(close(res.get("value"), 6.6743e-11 * 5.972e24 * 70 / 6.371e6**2), res)
    need(res.get("unit") == "N", res)


def i_is_a_variable(p):
    res = p.exec(declare("i", 2, unit="A"), declare("R", 10, unit="ohm"), evaluate("i * R"))
    need(res.get("value") == 20 and res.get("unit") == "V", res)


def correlated_results(p):
    res = p.exec(declare("L", 1, unit="m", err=0.5), evaluate("a = L; a - L"))
    need(res.get("ok") and res.get("value") == 0 and not res.get("err_rss"), res)


def solve_at_small_scale(p):
    res = p.exec(evaluate("solve(1e-20*x - 5e-20, x, 1)"))
    need(close(res.get("value"), 5), res)


def small_values_differ(p):
    res = p.exec(evaluate("m_e == m_p"))
    need(res.get("value") is False, res)


def integral_keeps_unit(p):
    res = p.exec(declare("F", 5, unit="N", err=0.1), evaluate("integrate(F*x, x, 0, 1)"))
    need(close(res.get("value"), 2.5) and res.get("unit") == "N" and close(res.get("err_rss"), 0.05), res)


def divergent_integral(p):
    res = p.exec(evaluate("integrate(1/x**2, x, -1, 1)"))
    need(res.get("code") == "ERR_DOMAIN", res)


def temperature_difference(p):
    res = p.exec(declare("m", 1, unit="kg"), declare("c", 4186, unit="J/(kg*K)"), declare("dT", 10, unit="delta_degC"),
                 evaluate("m * c * dT"))
    need(close(res.get("value"), 41860) and res.get("unit") == "J", res)


def exact_addition(p):
    res = p.exec(evaluate("1 + 2"))
    need(res.get("value") == 3, res)


def constants_2022(p):
    res = p.exec(evaluate("m_e"))
    need(res.get("value") == 9.1093837139e-31, res)


def constants_are_read_only(p):
    res = p.exec(evaluate("c_0 = 1"))
    need(res.get("ok") is False, res)


def pendulum(p):
    res = p.exec(declare("L", 145, unit="cm", err=0.4), evaluate("2*pi*sqrt(L/g_0)"))
    want = 2 * math.pi * math.sqrt(1.45 / 9.80665)
    need(close(res.get("value"), want) and res.get("unit") == "s", res)
    need(close(res.get("err_rss"), want / 2 * 0.4 / 145), res)


def counting_words(p):
    res = p.exec(declare("n", 1200, unit="count", err=35), declare("t", 1, unit="minutes"), evaluate("n / t"))
    need(close(res.get("value"), 20) and res.get("unit") == "1/s" and close(res.get("err_rss"), 35 / 60), res)


def mixed_units_are_refused(p):
    res = p.exec(declare("d", 5, unit="m"), declare("t", 3, unit="s"), evaluate("d + t"))
    need(res.get("code") == "ERR_DIMENSION_MISMATCH", res)


def deep_nesting(p):
    """The main thread has 1 MiB of stack on Windows and 8 MiB on Linux."""
    for depth, ok in ((60, True), (1000, False)):
        for opening in ("(", "sqrt("):
            res = p.exec(evaluate(opening * depth + "1" + ")" * depth))
            need(res.get("ok") is ok, f"{opening} x {depth}: {res}")
            need(ok or res.get("code") == "ERR_SYNTAX", res)
    code = "1"
    for level in range(3):
        code = f"integrate({code}, x{level}, 0, 1)"
    need(close(p.exec(evaluate(code)).get("value"), 1), "nested integrals")


def margin_of_a_curved_formula(p):
    """The first derivative of x**2 is zero at 0, so 1.2.0 said that the result had no uncertainty."""
    res = p.exec(declare("x", 0, err=0.5), evaluate("x**2"))
    need(res.get("value") == 0 and close(res.get("err_rss"), math.sqrt(2) / 4, 0.02), res)
    need(close(res["nonlinear"]["mean"], 0.25, 0.02) and res.get("notes"), res)
    low, high = res["nonlinear"]["interval_95"]
    need(0 <= low < 0.001 and close(high, 1.256, 0.03), res)  # chi-square, 1 degree of freedom, 97.5% / 4


def fit_of_a_logarithm(p):
    """A decay with errors of 5 to 9%, an ordinary fit. The expected values are those of a weighted straight line."""
    res = p.exec(declare("t", [1, 2, 3, 4], unit="s"), declare("N", [100, 60, 37, 22], err=[5, 5, 3, 2]), evaluate("f = fit_line(t, log(N))"))
    need(res.get("ok") is True, res)
    slope = res["bound_vars"]["f_slope"]
    need(close(slope["value"], -0.502473, 0.01) and slope["unit"] == "1/s" and close(slope["err_rss"], 0.031067, 0.05), res)


def units_as_people_write_them(p):
    for unit, value, si in (("J/(kg K)", 4186, 4186), ("N·m", 3, 3), ("m/s²", 9.8, 9.8), ("kΩ", 2, 2000), ("μF", 47, 47e-6)):
        res = p.exec(declare("q", value, unit=unit))
        need(close(res.get("value"), si), f"{unit}: {res}")
    heat = p.exec(declare("c", 4186, unit="J/(kg K)"), declare("m", 1, unit="kg"), declare("dT", 10, unit="delta_K"),
                  evaluate("c * m * dT"))
    need(close(heat.get("value"), 41860) and heat.get("unit") == "J", heat)
    res = p.exec(declare("c", 4186, unit="J/kg K"))
    need(res.get("ok") is False and "(" in res["error"], res)


def bind_with_code(p):
    res = p.exec(declare("z", 5), evaluate("3**2", bind="z"), evaluate("z*2"))
    need(res.get("value") == 18, res)


def peak_at_the_end_of_an_interval(p):
    res = p.exec(evaluate("integrate(exp(-x**2), x, 0, 1e6)"))
    need(close(res.get("value"), math.sqrt(math.pi) / 2, 1e-9), res)


def atomic_weights(p):
    weights = json.loads((ROOT / "tests" / "atomic_weights.json").read_text(encoding="utf-8"))
    run = p.run([evaluate(f"molar_mass({symbol})") for symbol in weights])
    for (symbol, want), res in zip(weights.items(), run, strict=True):
        need(close(res.get("value"), want / 1000, 1e-9), f"{symbol}: {res}")
    return f"{len(weights)} elements"


def shared_uncertainty_cases(p):
    """The margins that both engines are tested with, against exact values."""
    cases = json.loads((ROOT / "tests" / "uncertainty_cases.json").read_text(encoding="utf-8"))
    for case in cases:
        res = p.exec(*case["setup"], evaluate(case["code"]))
        if "error" in case:
            need(res.get("code") == case["error"] and case["contains"] in res["error"], f"{case['name']}: {res}")
            continue
        need(res.get("ok") is True, f"{case['name']}: {res}")
        if "err_rss" in case:
            need(abs(res["err_rss"] - case["err_rss"]) <= max(case["rel"] * case["err_rss"], 1e-15), f"{case['name']}: {res}")
            need(("nonlinear" in res) != case.get("exact", False), f"{case['name']}: {res}")
        if "mean" in case:
            need(abs(res["nonlinear"]["mean"] - case["mean"]) <= 0.02 * case["err_rss"], f"{case['name']}: {res}")
        for text in case.get("notes", []):
            need(any(text in note for note in res["notes"]), f"{case['name']}: {res}")
    return f"{len(cases)} cases"


def shared_cases(p):
    """The same files that both engines run: limits, statistics, fits and tests against NIST and other sources."""
    cases = []
    for name in ("data_cases.json", "engine_cases.json"):
        cases += json.loads((ROOT / "tests" / name).read_text(encoding="utf-8"))
    for case in cases:
        res = p.exec(*case["setup"], case.get("command") or evaluate(case["code"]))
        if "error" in case:
            need(res.get("code") == case["error"] and case.get("contains", "") in res["error"], f"{case['name']}: {res}")
            continue
        need(res.get("ok") is True, f"{case['name']}: {res}")
        for path, want in case["expect"].items():
            got = res
            for key in path.split("."):
                got = got[int(key)] if isinstance(got, list) else got.get(key)
            number = isinstance(want, (int, float)) and not isinstance(want, bool)
            same = isinstance(got, (int, float)) and abs(got - want) <= case["rel"] * abs(want) if number else got == want
            need(same, f"{case['name']}: {path} is {got}, expected {want}")
        for text in case.get("notes", []):
            need(any(text in note for note in res.get("notes", [])), f"{case['name']}: {res}")
    return f"{len(cases)} cases"


# --- MCP ------------------------------------------------------------------------------------------

def mcp_server(p):
    calls = [
        ("initialize", {}),
        ("tools/list", {}),
        ("tools/call", {"name": "cgrm_assert", "arguments": {"s": "L", "r": "len", "o": 145, "unit": "cm", "err": 0.4}}),
        ("tools/call", {"name": "cgrm_eval", "arguments": {"code": "2*pi*sqrt(L/g_0)"}}),
        ("tools/call", {"name": "cgrm_assert", "arguments": {"s": "x", "r": "v", "o": [1, 2, 3], "unit": "s"}}),
        ("tools/call", {"name": "cgrm_assert", "arguments": {"s": "y", "r": "v", "o": [2.1, 3.9, 6.2], "unit": "m"}}),
        ("tools/call", {"name": "cgrm_eval", "arguments": {"code": "f = fit_line(x, y)"}}),
        # Some clients send null for what the model left out.
        ("tools/call", {"name": "cgrm_assert", "arguments": {"s": "n", "r": "v", "o": 5, "unit": None, "err": None}}),
    ]
    lines = [json.dumps({"jsonrpc": "2.0", "id": n, "method": m, "params": a}) for n, (m, a) in enumerate(calls)]
    # A real client also sends this notification, and Windows clients may end lines with CRLF.
    lines.insert(1, json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}))
    run = subprocess.run([p.path, "mcp"], input="\r\n".join(lines).encode() + b"\r\n", capture_output=True, timeout=60)
    replies = [json.loads(line) for line in run.stdout.decode("utf-8").splitlines()]
    need(run.returncode == 0 and [r["id"] for r in replies] == list(range(len(calls))), run)
    need(replies[0]["result"]["serverInfo"]["version"] == source_version(), replies[0])
    names = {tool["name"] for tool in replies[1]["result"]["tools"]}
    need(names == {"cgrm_assert", "cgrm_query", "cgrm_eval", "cgrm_state"}, names)
    period = json.loads(replies[3]["result"]["content"][0]["text"])
    need(period["unit"] == "s" and close(period["value"], 2 * math.pi * math.sqrt(1.45 / 9.80665)), period)
    fit = json.loads(replies[6]["result"]["content"][0]["text"])
    need(close(fit["bound_vars"]["f_slope"]["value"], 2.05) and fit["bound_vars"]["f_slope"]["unit"] == "m/s", fit)
    need('"value":5' in replies[7]["result"]["content"][0]["text"], replies[7])


# --- The file -------------------------------------------------------------------------------------

def version_shown(p):
    text = subprocess.run([p.path, "--help"], capture_output=True, timeout=60).stdout.decode("utf-8")
    need(f"CGRM v{source_version()} " in text, text)
    return f"v{source_version()}"


def needs_nothing_installed(p):
    """`nothing else to install` is only true without the Visual C++ runtime, which Windows does not include."""
    data = Path(p.path).read_bytes()
    if data[:2] != b"MZ":
        return "not a Windows program, skipped"
    found = [dll for dll in (b"vcruntime", b"msvcp", b"api-ms-win-crt") if re.search(dll + rb"[\w-]*\.dll", data, re.I)]
    need(not found, f"depends on {found}")


def opens_no_connections(p):
    """The program talks only to the agent that starts it, so Windows' network library must not be in it."""
    data = Path(p.path).read_bytes()
    if data[:2] != b"MZ":
        return "not a Windows program, skipped"
    found = [dll for dll in (b"ws2_32.dll", b"winhttp.dll", b"wininet.dll") if dll in data.lower()]
    need(not found, f"depends on {found}")


def removed_commands(p):
    """A command of an older version says where to go, instead of the general help."""
    for name, instead in {"proxy": "CGRM-Lab", "ui": "CGRM-Lab", "init": "#in-your-agent", "bench": "removed"}.items():
        run = subprocess.run([p.path, name], capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        said = run.stderr.decode("utf-8")
        need(run.returncode == 2 and run.stdout == b"" and "removed in version 1.3.0" in said and instead in said, run)


def described_to_windows(p):
    """The file must say who made it. Without that, an unsigned program looks suspicious to people and to antivirus programs."""
    data = Path(p.path).read_bytes()
    if data[:2] != b"MZ":
        return "not a Windows program, skipped"
    for name, value in {"CompanyName": "Xue Studios LLC", "ProductName": "CGRM", "FileVersion": source_version()}.items():
        pattern = re.escape(name.encode("utf-16-le")) + rb"\0{2,6}" + re.escape(f"{value}\0".encode("utf-16-le"))
        need(re.search(pattern, data), f"{name} is not {value}")
    need(b'level="asInvoker"' in data, "the manifest does not say that it needs no privileges")


# Reads and answers a console window from inside, as a person would. It runs in its own process because a
# process can be attached to only one console.
CONSOLE_READER = r"""
import ctypes, sys
from ctypes import wintypes
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.restype = wintypes.HANDLE
class Key(ctypes.Structure):
    _fields_ = [("type", wintypes.WORD), ("down", wintypes.BOOL), ("repeat", wintypes.WORD), ("key", wintypes.WORD),
                ("scan", wintypes.WORD), ("char", wintypes.WCHAR), ("state", wintypes.DWORD)]
def open_console(name):
    handle = k.CreateFileW(name, 0xC0000000, 3, None, 3, 0, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        sys.exit(f"{name}: error {ctypes.get_last_error()}")
    return wintypes.HANDLE(handle)
k.FreeConsole()
if not k.AttachConsole(int(sys.argv[1])):
    sys.exit(f"AttachConsole: error {ctypes.get_last_error()}")
size, read = 9600, wintypes.DWORD()
text = ctypes.create_unicode_buffer(size + 1)
k.ReadConsoleOutputCharacterW(open_console("CONOUT$"), text, size, wintypes._COORD(0, 0), ctypes.byref(read))
keys = (Key * 2)(Key(1, True, 1, 13, 28, "\r", 0), Key(1, False, 1, 13, 28, "\r", 0))
k.WriteConsoleInputW(open_console("CONIN$"), keys, 2, ctypes.byref(read))
sys.stdout.buffer.write(text.value.encode("utf-8"))
"""


def double_click(p):
    """A double click must leave time to read. A terminal, a script and an agent must never wait for a key."""
    if os.name != "nt":
        return "not Windows, skipped"
    clicked = subprocess.Popen([p.path], creationflags=subprocess.CREATE_NEW_CONSOLE)
    try:
        time.sleep(2)
        need(clicked.poll() is None, "the window closed by itself")
        reader = subprocess.run([sys.executable, "-c", CONSOLE_READER, str(clicked.pid)], capture_output=True, timeout=30)
        text = reader.stdout.decode("utf-8")
        need("nothing to do in this window" in text and "CGRM-Lab" in text and "Press Enter" in text, text + reader.stderr.decode("utf-8", "replace"))
        need(clicked.wait(timeout=10) == 0, "Enter did not close it")
    finally:
        if clicked.poll() is None:
            clicked.kill()
    others = {
        "a terminal": (["cmd", "/d", "/c", p.path], {"creationflags": subprocess.CREATE_NEW_CONSOLE}),
        "a hidden console": ([p.path], {"creationflags": subprocess.CREATE_NO_WINDOW}),
        "piped input": ([p.path], {"creationflags": subprocess.CREATE_NEW_CONSOLE, "stdin": subprocess.DEVNULL}),
        "piped output": ([p.path], {"creationflags": subprocess.CREATE_NEW_CONSOLE, "stdout": subprocess.PIPE}),
    }
    for name, (command, options) in others.items():
        run = subprocess.Popen(command, **options)
        try:
            need(run.wait(timeout=10) == 0, f"exit code {run.returncode} from {name}")
        except subprocess.TimeoutExpired:
            run.kill()
            raise AssertionError(f"it waits for a key when started from {name}") from None


CHECKS = [
    version_shown, needs_nothing_installed, opens_no_connections, described_to_windows, double_click,
    removed_commands, pendulum, counting_words, mixed_units_are_refused, case_sensitive_names, i_is_a_variable,
    correlated_results, solve_at_small_scale, small_values_differ, integral_keeps_unit, divergent_integral,
    temperature_difference, exact_addition, constants_2022, constants_are_read_only, deep_nesting,
    margin_of_a_curved_formula, fit_of_a_logarithm, units_as_people_write_them, bind_with_code,
    peak_at_the_end_of_an_interval, atomic_weights, shared_cases, shared_uncertainty_cases, mcp_server,
]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    program = Program(sys.argv[1])
    lines, failed = [], 0
    for check in CHECKS:
        name = check.__name__.replace("_", " ")
        try:
            detail = check(program)
            lines.append(f"ok    {name}" + (f" ({detail})" if detail else ""))
        except Exception as error:  # a crash of the program is a failed check, not the end of the run
            failed += 1
            lines.append(f"FAIL  {name}: {type(error).__name__}: {str(error)[:600]}")
        print(lines[-1], flush=True)
    size = os.path.getsize(program.path)
    lines.append(f"{len(CHECKS) - failed} of {len(CHECKS)} checks passed. The program has {size:,} bytes ({size / 1e6:.1f} MB).")
    print(lines[-1])
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as out:
            out.write("```\n" + "\n".join(lines) + "\n```\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
