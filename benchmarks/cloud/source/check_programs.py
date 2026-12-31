"""Asks each backpack one good request for every question and compares what it says with the right answer.

    python source/check_programs.py

This is not the benchmark: no model takes part. It shows that a question can be answered with its backpack, and that two
calculations made apart agree. A difference is a fault of the engine, of the question or of the request, and has to be looked at.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

CLOUD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CLOUD))
import packs  # noqa: E402
from grade import grade  # noqa: E402
from q_picture import COLORS, H, W  # noqa: E402


def near_color(hexa: str) -> str:
    rgb = [int(hexa.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return min(COLORS, key=lambda n: sum((a - b) ** 2 for a, b in zip(COLORS[n], rgb)))


def of_picture(data: dict, at: str) -> Any:
    what, *who = at.split(":")
    regions = data["semantic"]["regions"]
    named = lambda color: [r for r in regions if near_color(r["color"]) == color]
    if what == "count":
        # The ones that it measured and the ones that it saw but found too small to measure.
        return data["semantic"]["region_count"] + data["semantic"].get("small_details", 0)
    if what == "largest":
        return near_color(max(regions, key=lambda r: r["area_pct"])["color"])
    first = max(named(who[0]), key=lambda r: r["area_pct"])
    px = H / 2
    if what == "area":
        return sum(r["area_pct"] for r in named(who[0]))
    if what == "radius":
        return (first["major_radius"] + first["minor_radius"]) / 2 * px
    if what == "x":
        return W / 2 + first["cx"] * px
    if what == "lean":
        a = abs(first["angle_deg"]) % 180
        return min(a, 180 - a)
    if what == "corners":
        return first.get("corners") or "no corners"
    if what == "aspect":
        return first["major_radius"] / first["minor_radius"]
    if what == "hole":
        return first["inner_radius"] / first["major_radius"]
    second = named(who[1])[0]
    if what == "distance":
        return math.hypot(first["cx"] - second["cx"], first["cy"] - second["cy"]) * px
    # The rectangles stand upright, so the half width is one of the two radii.
    half = lambda r: r["minor_radius"] if abs(abs(r["angle_deg"]) % 180 - 90) < 5 else r["major_radius"]
    return ((second["cx"] - half(second)) - (first["cx"] + half(first))) * px


def of_logic(data: dict, at: str) -> Any:
    found = data["outcome"]["data"]
    if at == "status":
        return data["status"]
    if at == "true_names":
        return ", ".join(k for k, v in found["witness_or_counterexample"].items() if v)
    if at == "order":
        return ", ".join(sorted(found["first_solution"], key=found["first_solution"].get))
    if at == "digits":
        return "".join(str(v) for _, v in sorted(found["first_solution"].items()))
    if at == "cycle":
        return ", ".join(found["cycle_detected"][:-1])
    if at == "matches":
        return ", ".join(m.split("(")[1].split(",")[0] for m in found["matches"])
    return found[at]


def value(q: dict, check: dict, result: packs.Result) -> Any:
    """What a careful reader takes from the report."""
    data, at = json.loads(result.text), check["at"]
    if q["pack"] == "cgrm":
        return data[-1]["hex"][2:] if q["kind"] == "hex" else data[-1][at]
    if q["pack"] == "figure":
        commands = json.loads(check["request"])[:-1] + [{"op": "eval", "code": at}]
        return json.loads(packs.run("cgrm", json.dumps(commands)).text)[-1]["value"] * check["factor"]
    if q["pack"] == "logic":
        return of_logic(data, at)
    if q["pack"] == "picture":
        return of_picture(data, at)
    if at == "peak_below_1210":
        return next(f for f in data["top_peaks_hz"] if f < 1200)
    if at == "peak_above_1000":
        return next(f for f in data["top_peaks_hz"] if f > 1000)
    if at == "peak_false":
        return next(f for f in data["top_peaks_hz"] if all(abs(f - 3100 * k) > 5 for k in (1, 2, 3)))
    if at == "com_y_plus_30":
        return data["center_of_mass_mm"][1] + 30
    if at == "assembly_com_x":
        return data["assembly"]["weighted_center_of_mass_mm"][0]
    if at == "inertia_y":
        return data["inertia_diagonal_kg_m2"][1]
    return data[at]


def main() -> int:
    questions = {q["id"]: q for q in json.loads((CLOUD / "questions.json").read_text(encoding="utf-8"))["questions"]}
    checks = json.loads((CLOUD / "source" / "checks.json").read_text(encoding="utf-8"))
    faults = 0
    for name, check in checks.items():
        q = questions[name]
        result = packs.run(q["pack"], check["request"], CLOUD / "pictures" / q["picture"] if q.get("picture") else None)
        try:
            got = value(q, check, result) if result.ok else None
            verdict, _, remark = grade(q, f"ANSWER: {got}", result.picture) if result.ok else ("refused", None, result.text[:600])
        except (KeyError, IndexError, StopIteration, TypeError, ValueError) as e:
            got, verdict, remark = None, "unreadable", f"{type(e).__name__} {e} in {result.text[:600]}"
        faults += verdict != "right"
        print(f"{verdict:<10} {name:<26} right {str(q['truth'])[:40]:<40} engine {str(got)[:60]} {remark}")
        if verdict not in ("right", "refused"):
            print("     ", result.text[:900])
    print(f"{len(checks)} questions, {faults} to look at")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
