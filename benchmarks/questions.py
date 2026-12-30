"""48 questions in plain words, with answers worked out in exact arithmetic wherever there is one.

The numbers come from a fixed seed, so everyone gets the same questions. Half of the claims and half
of the comparisons are true: a tool that says no to everything would score half.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Question:
    id: str
    kind: str  # "number" or "yes_no"
    text: str
    truth: float | bool


def build(seed: int = 2026, each: int = 8) -> list[Question]:
    rng = random.Random(seed)
    out: list[Question] = []

    for n in range(each):  # long sums
        a, b, c, d, e, f = (rng.randint(1100, 39999), rng.randint(300, 1999), rng.randint(10000, 999999),
                            rng.choice([6, 7, 9, 11]), rng.randint(21, 59), rng.choice([13, 17, 19, 23]))
        out.append(Question(f"sum-{n + 1}", "number",
                            f"What is (({a} * {b}) - ({c} / {d}) + {e}^3) / {f}?",
                            float((a * b - Fraction(c, d) + e**3) / f)))

    for n in range(each):  # two huge products that almost cancel
        m, k, d = rng.randint(999100, 999990), rng.randint(2, 9), rng.choice([3, 7, 9, 11])
        out.append(Question(f"cancel-{n + 1}", "number",
                            f"What is ({m + k} * {m - k}) - {m}^2 + 1/{d}?",
                            float((m + k) * (m - k) - m**2 + Fraction(1, d))))

    for n in range(each):  # compound growth
        start, rate, years = rng.randint(1200, 95000), rng.randint(125, 975), rng.randint(9, 30)
        out.append(Question(f"growth-{n + 1}", "number",
                            f"{start} grows {rate / 100:.2f}% a year. How much is it after {years} years?",
                            float(start * (1 + Fraction(rate, 10000)) ** years)))

    for n in range(each):  # physics with units to convert
        if n % 2:
            length, g = rng.randint(35, 480), 9.80665
            out.append(Question(f"units-{n + 1}", "number",
                                f"A pendulum is {length} cm long and g is {g} m/s^2. How many seconds does one full "
                                "small swing take?", 2 * math.pi * math.sqrt(length / 100 / g)))
        else:
            mass, speed = rng.randint(700, 2600), rng.randint(31, 149)
            out.append(Question(f"units-{n + 1}", "number",
                                f"A car of {mass} kg moves at {speed} km/h. What is its kinetic energy in joules?",
                                float(Fraction(mass, 2) * (speed * Fraction(1000, 3600)) ** 2)))

    for n in range(each):  # is a product over a limit that it almost touches
        a, b, over = rng.randint(111, 499), rng.randint(51, 199), n % 2 == 0
        limit = Fraction(a * b, 100) + Fraction(-1 if over else 1, 100)
        out.append(Question(f"limit-{n + 1}", "yes_no",
                            f"Is {a / 10} * {b / 10} greater than {float(limit):.2f}?", over))

    for n in range(each):  # a claim that is right, or off by one
        a, b, c, true = rng.randint(41, 989), rng.randint(41, 989), rng.randint(3, 199), n % 2 == 1
        claim = a * b + c + (0 if true else rng.choice([-1, 1]))
        out.append(Question(f"claim-{n + 1}", "yes_no", f"Is it true that ({a} * {b}) + {c} = {claim}?", true))

    return out
