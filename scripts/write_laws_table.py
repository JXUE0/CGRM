"""Write LAWS.md from the library of laws. A test checks that it is up to date.

    python scripts/write_laws_table.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

INTRO = """# Known laws

`law()` writes the formula of a law, solved for what you ask, and the engine calculates it with its units and uncertainty.

```
law(pendulum, g, L=L, T=T)             the name, what you want, and the values
g = law(pendulum, L=L, T=T)            the only symbol without a value is what you want
f = fit_line(L, T**2)
law(pendulum, g, f)                    from the slope of a line
law("swinging weight")                 without values: which laws are near those words
```

- **Nothing is assumed.** A name, symbol, value or unit that is missing or wrong is an error that says what to write. Only constants of nature, such as `h`, have a value of their own. A plain `0` is 0 of any unit, except a temperature.
- **The result says which formula was used and when it holds,** in `notes`.
- **The unit of a slope and its axes say which line it is.** If the axes are the other way round, the slope is inverted and the note says so.
- **Angles** go up to 90 deg. Declare them with `"unit":"deg"`.

## Which laws are here

The first ones are those whose mistake the units can't show: a factor such as 1/2 or 4π², an exponential, or a sum of inverses. `F = m*a` isn't here, because any other product of a mass and an acceleration is the same formula. `m*v**2` for the kinetic energy has the right unit and is wrong.

Each law has a worked example from its source in [`tests/laws_cases.json`](tests/laws_cases.json), and every symbol and line is checked against the others in [`tests/test_laws.py`](tests/test_laws.py).
"""

ADD = """
## Adding a law

Add it to `src/cgrm/laws.json` and copy the file to `cgrm-rs/src/laws.json`. It needs:

- **`symbols`:** the first one is what the law is usually written for. `also` has other names for it, and `hint` what to write when it has no value.
- **`solve`:** a formula for every symbol. If one has two solutions, `holds` says which one is given.
- **`lines`:** the plots that are straight, and what their slope gives. Two lines of a law can't have the same units.
- **`holds`:** when it is true, with the most important condition first, because a model reads that part before it uses the law. An empirical law says so, with its range.
- **`about` and `hints`:** words of a question that is about it, in English and Spanish, in lower case and without accents. At least one word of `about` has to be in the question. `hints` only put a law before another.
- **`source`,** and an example in `tests/laws_cases.json` with a published result, not one calculated from the same formula.

Then run `python scripts/write_laws_table.py`.

## What can't be here yet

A law that needs an integral, a differential equation or a table of values, and a concept with nothing to calculate.
"""


def table() -> str:
    from cgrm.laws import library

    fields: dict[str, list] = {}
    for law in library():
        fields.setdefault(law.field, []).append(law)
    out = [INTRO]
    for field, laws in fields.items():
        out.append(f"\n### {field[0].upper()}{field[1:]}\n\n| Law | Formula | Symbols | Line | Holds for |\n| :--- | :--- | :--- | :--- | :--- |\n")
        for law in laws:
            lines = "<br>".join(f"`{line.y}` against `{line.x}` gives {', '.join(law.gives(line))}" for line in law.lines)
            symbols = "<br>".join(f"`{s.s}` {s.meaning}" + (f", {s.unit}" if s.unit not in ("1", "any", "rad") else "") for s in law.symbols)
            out.append(f"| `{law.name}` | `{law.main}` | {symbols} | {lines} | {law.holds}. <br>*{law.source}* |\n")
    return "".join([*out, ADD])


if __name__ == "__main__":
    (ROOT / "LAWS.md").write_text(table(), encoding="utf-8")
