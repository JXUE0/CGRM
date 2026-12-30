"""The benchmark must not mark a right answer as wrong. These are the ways the first one did."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from grading import grade_number, grade_yes_no  # noqa: E402
from questions import build  # noqa: E402

CANCEL = -27 / 7
PRIMES = 358605817 / 133


@pytest.mark.parametrize(
    "text",
    [
        "-27/7",
        "The result is **-27/7**",
        "ANSWER: -27/7 \u2248 -3.857142857",
        "-3.(857142)",
        "-3.857142 857142...",
        "$-3.\\overline{857142}$",
        "\\[ \\boxed{-\\frac{27}{7}} \\]".replace("-\\frac{27}", "\\frac{-27}"),
        "\u22123.857142857",
        "First I get 999962000357.\nANSWER: -3.8571428571",
        "Respuesta: -3,857142857",
    ],
)
def test_right_answers_in_other_shapes(text: str) -> None:
    assert grade_number(text, CANCEL)[0] == "right"


@pytest.mark.parametrize("text", ["358605817/133", "2,696,284.338346", "2 696 284.338346", "2.696284338e6", "2.696284338 \u00d7 10^6"])
def test_large_numbers(text: str) -> None:
    assert grade_number(text, PRIMES)[0] == "right"


@pytest.mark.parametrize("text", ["ANSWER: 7", "ANSWER: -3.85", "-27/8", "ANSWER: 3.857142857"])
def test_wrong_answers_stay_wrong(text: str) -> None:
    assert grade_number(text, CANCEL)[0] == "wrong"


def test_no_number_is_unreadable() -> None:
    assert grade_number("I am not sure.", CANCEL) == ("unreadable", None)


@pytest.mark.parametrize(
    ("text", "truth", "verdict"),
    [("ANSWER: no", False, "right"), ("ANSWER: Yes.", False, "wrong"), ("Falso", False, "right"),
     ("It could be yes or no", True, "unreadable")],
)
def test_yes_no(text: str, truth: bool, verdict: str) -> None:
    assert grade_yes_no(text, truth)[0] == verdict


def test_questions_are_fixed_and_balanced() -> None:
    questions = build()
    assert questions == build()
    assert len(questions) == 48 and len({q.id for q in questions}) == 48
    yes_no = [q.truth for q in questions if q.kind == "yes_no"]
    assert yes_no.count(True) == yes_no.count(False) == 8


def test_every_question_accepts_its_own_answer() -> None:
    for q in build():
        if q.kind == "number":
            assert grade_number(f"ANSWER: {q.truth!r}", float(q.truth))[0] == "right", q.id
        else:
            assert grade_yes_no(f"ANSWER: {'yes' if q.truth else 'no'}", bool(q.truth))[0] == "right", q.id
