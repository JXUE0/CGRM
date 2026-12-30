"""Read a model's answer the way a person would, so that a right answer never counts as wrong.

The first benchmark took the last number in the reply. "-27/7" became 7 and "-3.(857142)" became
857142, so correct answers were marked as errors. This reader understands fractions, repeating
decimals, powers of ten, thousands separators and LaTeX.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

_NUM = r"[-+]?(?:\d{1,3}(?:[, \u00a0\u2009\u202f]\d{3})+(?!\d)|\d+)"
_DEC = r"(?:[.,]\d*(?:\(\d+\)|(?: \d{3,6})+(?=\s*(?:\.\.\.|\u2026)))?)?"
_EXP = r"(?:[eE][-+]?\d+|\s*(?:\*|x|\u00d7)\s*10\s*(?:\^|\*\*)\s*\(?[-+]?\d+\)?)?"
_ONE = _NUM + _DEC + _EXP
_QUANTITY = re.compile(rf"(?<![\w.])({_ONE})(?:\s*/\s*({_ONE}))?")
_ANSWER = re.compile(r"answer\s*[:=]\s*(.+)", re.I)
_YES = re.compile(r"\b(yes|true|verdadero|s\u00ed|si)\b", re.I)
_NO = re.compile(r"\b(no|not|false|falso)\b", re.I)


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("**", " ").replace("$", " ").replace("\u2212", "-").replace("\u2013", "-")
    text = re.sub(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", text)
    text = re.sub(r"\\overline\s*\{(\d+)\}", r"(\1)", text)
    text = re.sub(r"\\(?:boxed|text|mathrm)\s*\{([^{}]*)\}", r" \1 ", text)
    text = text.replace("\\times", "*").replace("\\cdot", "*").replace("\\,", "").replace("{,}", ",")
    text = re.sub(r"10\s*\^\s*\{([-+]?\d+)\}", r"10^\1", text)
    return re.sub(r"\\[\[\]()]", " ", text)


def _to_fraction(raw: str) -> Fraction:
    raw = raw.strip()
    exp = 0
    m = re.search(r"(?:[eE]|\s*(?:\*|x|\u00d7)\s*10\s*(?:\^|\*\*)\s*\(?)([-+]?\d+)\)?$", raw)
    if m:
        exp, raw = int(m.group(1)), raw[: m.start()]
    raw = re.sub(r"[ \u00a0\u2009\u202f]", "", raw)
    if "." in raw or raw.count(",") > 1 or re.fullmatch(r"[-+]?\d{1,3},\d{3}", raw):
        raw = raw.replace(",", "")
    raw = raw.replace(",", ".")  # what is left is a decimal comma
    sign = -1 if raw.startswith("-") else 1
    raw = raw.lstrip("+-")
    m = re.fullmatch(r"(\d+)\.(\d*)\((\d+)\)", raw)
    if m:
        whole, fixed, rep = m.groups()
        value = Fraction(int(whole + fixed), 10 ** len(fixed))
        value += Fraction(int(rep), (10 ** len(rep) - 1) * 10 ** len(fixed))
    else:
        value = Fraction(raw.rstrip(".") or "0")
    return sign * value * Fraction(10) ** exp


def quantities(text: str) -> list[float]:
    """Every quantity written in the text, with a fraction read as one value."""
    out = []
    for m in _QUANTITY.finditer(_clean(text)):
        try:
            value = _to_fraction(m.group(1))
            if m.group(2):
                value /= _to_fraction(m.group(2))
            out.append(float(value))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    return out


def _answer_part(text: str) -> tuple[str, bool]:
    """The line that states the answer, and whether the model marked it as such."""
    clean = _clean(text)
    marked = _ANSWER.findall(clean)
    if marked:
        return marked[-1], True
    lines = [line for line in clean.splitlines() if line.strip()]
    return (lines[-1] if lines else ""), False


def grade_number(text: str, truth: float, rel_tol: float = 1e-5) -> tuple[str, float | None]:
    """('right' | 'wrong' | 'unreadable', the value that was read)."""
    part, marked = _answer_part(text)
    found = quantities(part)
    if not found:
        return "unreadable", None
    # "ANSWER: -27/7 = -3.857" states one value twice, so the first one is the answer.
    candidates = found[:1] if marked else found
    for value in candidates:
        if math.isclose(value, truth, rel_tol=rel_tol, abs_tol=1e-9):
            return "right", value
    return "wrong", candidates[-1]


def grade_yes_no(text: str, truth: bool) -> tuple[str, bool | None]:
    part, _ = _answer_part(text)
    yes, no = bool(_YES.search(part)), bool(_NO.search(part))
    if yes == no:
        return "unreadable", None
    return ("right" if yes == truth else "wrong"), yes
