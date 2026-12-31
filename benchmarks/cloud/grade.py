"""Reads the final answer of a reply and compares it with the right one. It never knows which side wrote the reply."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import figures  # noqa: E402
from grading import _answer_part, grade_yes_no, quantities  # noqa: E402

TOLERANCE = 1e-3
_POWER = re.compile(r"10([\u207b\u207a]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)")
_DIGITS = str.maketrans("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b\u207a", "0123456789-+")
_THOUSANDS = re.compile(r"\\[,;!:]\s*(?=\d{3})")


def _plain(text: str) -> str:
    text = _THOUSANDS.sub("", text).replace("\\approx", "").replace("\u2248", "")
    return _POWER.sub(lambda m: "10^" + m[1].translate(_DIGITS), text)


def names(text: str, choices: list[str]) -> list[str]:
    """The names of the question that the answer line has, in the order in which it has them."""
    part, _ = _answer_part(text)
    found = [(m.start(), n) for n in choices if (m := re.search(rf"(?<!\w){re.escape(n)}(?!\w)", part, re.I))]
    return [n for _, n in sorted(found)]


def number(text: str, q: dict[str, Any]) -> tuple[str, float | None]:
    part, _ = _answer_part(_plain(text))
    found = quantities(part)
    if not found:
        return "unreadable", None
    truth = q["truth"]
    if q.get("exact"):
        right = found[0] == truth
    else:
        right = math.isclose(found[0], truth, rel_tol=q.get("tol", TOLERANCE), abs_tol=q.get("abs", 0.0))
    return ("right" if right else "wrong"), found[0]


def grade(q: dict[str, Any], text: str, picture: str | None = None) -> tuple[str, Any, str]:
    """('right' | 'wrong' | 'unreadable', what was read, a remark)."""
    kind = q["kind"]
    if kind == "number":
        return *number(text, q), ""
    if kind == "yes_no":
        return *grade_yes_no(text, q["truth"]), ""
    if kind == "hex":
        found = re.findall(r"(?<![0-9a-fA-F])(?:0x)?([0-9a-fA-F]{8})(?![0-9a-fA-F])", _answer_part(text)[0].replace("_", ""))
        return ("right" if found and found[-1].lower() == q["truth"] else "wrong" if found else "unreadable"), found[-1] if found else None, ""
    if kind in ("set", "order"):
        read = names(text, q["choices"])
        if not read:
            return "unreadable", None, ""
        same = read == q["truth"] if kind == "order" else sorted(read) == sorted(q["truth"])
        return ("right" if same else "wrong"), read, ""
    if kind == "figure":
        verdict, read = number(text, q)
        fault = figures.check(picture, q["data"], q["curve"], q["bars"]) if picture else "there is no drawing"
        remark = "; ".join(x for x in (f"drawing: {fault}" if fault else "", "" if verdict == "right" else f"number: {verdict}") if x)
        return ("right" if not remark else "wrong" if verdict != "unreadable" or picture else "unreadable"), read, remark
    raise ValueError(kind)


def svg_in(text: str) -> str | None:
    """The last complete picture that a reply holds."""
    found = re.findall(r"<svg\b.*?</svg>", text, flags=re.S | re.I)
    return found[-1] if found else None
