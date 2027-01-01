"""The library of known laws: what each one says, how to ask for it, and which ones a question is about.

``laws.json`` holds the laws. The Rust crate has the same file, and a test compares both copies. This module has no
numbers: the engine evaluates the formulas, so units and uncertainty go through them as through any other.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from typing import Any

from cgrm.dsl import LawNode, parse_dsl_program
from cgrm.schema import BinaryNode, UnaryNode, VarNode

MAX_FOUND = 3  # laws given for one question, so that the text for the model doesn't grow with the library

USAGE = "law(name, wanted, symbol=value, ...)"
NOT_HERE = "Write the formula yourself, and say in the answer that it does not come from the library."
NAME_FIT = "Give the fit a name first: f = fit_line(x, y); then write f in law()."


class LawError(ValueError):
    """A law that can't be used as it was asked for, with what to write instead."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass(frozen=True)
class Symbol:
    s: str
    meaning: str
    unit: str
    also: tuple[str, ...] = ()
    default: str | None = None  # a constant of nature, used unless the question gives another value
    hint: str | None = None

    def __str__(self) -> str:
        unit = {"1": "", "any": "", "rad": " (angle)"}.get(self.unit, f" ({self.unit})")
        return f"{self.s} {self.meaning}{unit}"


@dataclass(frozen=True)
class Line:
    """Two quantities of a law that form a straight line, and what its slope says."""

    y: str
    x: str
    slope: dict[str, str]


@dataclass(frozen=True)
class Law:
    name: str
    field: str
    symbols: tuple[Symbol, ...]
    solve: dict[str, str]
    holds: str
    source: str
    alias: tuple[str, ...] = ()
    about: tuple[str, ...] = ()
    hints: tuple[str, ...] = ()
    lines: tuple[Line, ...] = ()
    constants: dict[str, tuple[float, str]] = field(default_factory=dict)

    def symbol(self, name: str) -> Symbol | None:
        """The symbol with this name, or with this meaning: ``L``, ``length``."""
        for sym in self.symbols:
            if sym.s == name:
                return sym
        words = plain(name)
        for sym in self.symbols:
            if name in sym.also or plain(sym.meaning.split(",")[0]) == words:
                return sym
        return None

    @property
    def names(self) -> str:
        return ", ".join(sym.s for sym in self.symbols)

    def call(self, wanted: str) -> str:
        """How to ask for a symbol: ``law(pendulum, g, L=L, T=T)``."""
        needed = needs(self.solve[wanted])
        values = "".join(f", {sym.s}={sym.s}" for sym in self.symbols if sym.s in needed and sym.default is None)
        return f"law({self.name}, {wanted}{values})"

    @property
    def main(self) -> str:
        """The law as people know it: its first symbol, solved."""
        first = self.symbols[0].s
        return f"{first} = {self.solve[first]}"

    def describe(self, fits: bool = True) -> str:
        condition = self.holds.split(". ")[0]
        text = f"{self.name}: {self.main}, with {'; '.join(map(str, self.symbols))}. {condition}."
        if fits and self.lines:
            line = self.lines[0]
            first = self.gives(line)[0]
            needed = needs(line.slope[first])
            rest = "".join(f", {sym.s}={sym.s}" for sym in self.symbols if sym.s in needed)
            text += f" From a line: f = fit_line({line.x}, {line.y}); law({self.name}, {first}, f{rest})."
        return text

    def gives(self, line: Line) -> list[str]:
        """What the slope of a line gives, in the order of the symbols."""
        return [sym.s for sym in self.symbols if sym.s in line.slope]

    def lines_text(self) -> str:
        return " or ".join(f"fit_line({line.x}, {line.y})" for line in self.lines)


def plain(text: str) -> str:
    """Lower case, without accents, and with one space between words."""
    letters = (c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", "".join(letters)).strip()


@lru_cache(maxsize=1)
def library() -> tuple[Law, ...]:
    raw = json.loads(files("cgrm").joinpath("laws.json").read_text(encoding="utf-8"))
    laws = []
    for law in raw:
        symbols = tuple(
            Symbol(x["s"], x["is"], x["unit"], tuple(x.get("also", ())), x.get("default"), x.get("hint")) for x in law["symbols"]
        )
        laws.append(
            Law(
                name=law["name"],
                field=law["field"],
                symbols=symbols,
                solve=law["solve"],
                holds=law["holds"],
                source=law["source"],
                alias=tuple(law.get("alias", ())),
                about=tuple(law.get("about", ())),
                hints=tuple(law.get("hints", ())),
                lines=tuple(Line(**line) for line in law.get("lines", ())),
                constants={k: tuple(v) for k, v in law.get("constants", {}).items()},
            )
        )
    return tuple(laws)


@lru_cache(maxsize=1024)
def formula(text: str) -> Any:
    """A formula of the library as the engine reads it."""
    return parse_dsl_program(text)[0].expr


@lru_cache(maxsize=1024)
def needs(text: str) -> frozenset[str]:
    """The names in a formula."""
    found: set[str] = set()
    pending = [formula(text)]
    while pending:
        node = pending.pop()
        if isinstance(node, VarNode):
            found.add(node.name)
        elif isinstance(node, UnaryNode):
            pending.append(node.a)
        elif isinstance(node, BinaryNode):
            pending += [node.a, node.b]
    return frozenset(found)


# --- Finding a law ---


def find(name: str) -> Law | None:
    """The law with exactly this name. Spaces, hyphens, accents and capitals don't count."""
    key = plain(name)
    return next((law for law in library() if key in (plain(x) for x in (law.name, *law.alias))), None)


def search(text: str, limit: int = MAX_FOUND) -> list[Law]:
    """The laws that a text is about, the closest ones first. Empty if it names none."""
    padded = f" {plain(text)} "

    def count(words: Sequence[str]) -> int:
        return sum(f" {word}" in padded for word in words)

    scored = []
    for law in library():
        about = count(law.about) + 2 * (f" {plain(law.name)} " in padded)
        if about:
            scored.append((-(2 * about + count(law.hints)), law))
    scored.sort(key=lambda item: item[0])
    return [law for _, law in scored[:limit]]


def _distance(a: str, b: str) -> int:
    """How many letters have to change to go from one word to the other."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def unknown(name: str, args: Sequence[tuple[str | None, Any]] = ()) -> LawError:
    """Say that a law isn't in the library, and which ones have a name or a subject near it."""
    key = plain(name)
    near = [law for law in library() if _distance(plain(law.name), key) <= 2]
    near += [law for law in search(name) if law not in near]
    words = set(key.split())
    near += [law for law in library() if law not in near and words & set(plain(law.name).split())]
    hint = NOT_HERE
    if near:
        listed = " ".join(law.describe(fits=False) for law in near[:MAX_FOUND])
        hint = f"The nearest ones are: {listed}"
        first = args[0][1] if args and args[0][0] is None else None
        wanted = near[0].symbol(first.name) if len(near) == 1 and isinstance(first, VarNode) else None
        if wanted is not None:
            hint += f" If that is the law you mean, write {near[0].call(wanted.s)}."
        hint += f" If none is the law you mean: {NOT_HERE[0].lower()}{NOT_HERE[1:]}"
    return LawError(f"The library has no law '{name}'.", hint)


def for_question(text: str, fits: bool = True) -> str:
    """The laws that a question may need, one per line, for the instructions of a model. Empty if there are none."""
    return "\n".join(f"- {law.describe(fits)}" for law in search(text))


# --- Reading a call ---


@dataclass(frozen=True)
class Call:
    law: Law
    wanted: str | None
    values: dict[str, Any]  # symbol -> expression
    fit: Any = None  # name of a fit, or the expression of a slope


def read(node: LawNode, fit_named: Callable[[str], str | None]) -> Call:
    """Sort the arguments of ``law()``. ``fit_named`` says which fit a name belongs to: ``f`` and ``f_slope`` are of ``f``."""
    law = find(node.name)
    if law is None:
        raise unknown(node.name, node.args)
    example = f"Write {USAGE}. {law.describe()}"
    if not node.args:
        raise LawError(f"law({law.name}) needs the values that you know.", example)
    wanted: str | None = None
    values: dict[str, Any] = {}
    fit: Any = None
    for i, (key, expr) in enumerate(node.args):
        name = expr.name if isinstance(expr, VarNode) else None
        if key is None:
            sym = law.symbol(name) if name is not None else None
            if sym is not None and i == 0:
                wanted = sym.s
                continue
            fitted = fit_named(name) if name is not None else None
            if fitted is not None:
                key, name = "fit", fitted
            elif sym is not None:
                key = sym.s
            else:
                if i == 0 and name is not None:
                    raise LawError(
                        f"{law.name} doesn't calculate {name}. Its symbols are {law.names}.",
                        f"{law.describe(fits=False)} If none of them is what the question asks for, it needs another law: "
                        "write its formula yourself.",
                    )
                what = f"'{name}'" if name is not None else "a value"
                raise LawError(f"law({law.name}) has {what} without its symbol.", example)
        elif key in ("fit", "slope") or name is not None and fit_named(name) is not None and law.symbol(key) is None:
            key = "fit"
        if key == "fit":
            if fit is not None:
                raise LawError(f"law({law.name}) takes one fit.", example)
            fitted = fit_named(name) if name is not None else None
            fit = fitted if fitted is not None else expr
            continue
        sym = law.symbol(key)
        if sym is None and key in law.constants:
            usage = law.call(wanted) if wanted is not None else USAGE
            raise LawError(f"{law.name} has the value of {key} already.", f"Leave {key} out: {usage}.")
        if sym is None:
            raise LawError(f"The law {law.name} has no '{key}'. Its symbols are {law.names}.", law.describe(fits=False) + hints(law.symbols))
        if sym.s in values:
            given = {s.s for s in map(law.symbol, (k for k, _ in node.args if k is not None)) if s is not None}
            empty = [s for s in law.symbols if s.s not in given | {wanted}]
            missing = f" Without a value: {', '.join(map(str, empty))}." if empty else ""
            usage = law.call(wanted) if wanted is not None else USAGE
            raise LawError(f"law({law.name}) has {sym.s} twice.{missing}", f"Write each symbol once: {usage}. {law.describe(fits=False)}")
        values[sym.s] = expr
    if wanted in values:
        empty = [sym for sym in law.symbols if sym.s not in values and sym.default is None]
        others = f"If you want {empty[0].s}, write {law.call(empty[0].s)}." if len(empty) == 1 else f"Its symbols are {law.names}."
        raise LawError(
            f"law({law.name}) has a value for {wanted}, which is what you ask for.",
            f"{others} If you want {wanted}, take {wanted}=... out.",
        )
    return Call(law, wanted, values, fit)


def _undefined(call: Call, defined: Callable[[Any], bool]) -> list[Symbol]:
    """The symbols whose value is a variable that nothing declared."""
    values = ((sym, call.values.get(sym.s)) for sym in call.law.symbols)
    return [sym for sym, value in values if isinstance(value, VarNode) and not defined(value)]


def wanted_symbol(call: Call, defined: Callable[[Any], bool]) -> str:
    """What a call without a fit asks for: the symbol it names, or the only one without a value.

    ``defined`` says whether a variable has a value: ``R2=R2`` gives none when nothing declared ``R2``.
    """
    if call.wanted is not None:
        return call.wanted
    law = call.law
    empty = [sym for sym in law.symbols if sym.s not in call.values]
    if len([sym for sym in empty if sym.default is None]) == 1:
        return next(sym.s for sym in empty if sym.default is None)
    if len(empty) == 1:
        return empty[0].s
    if not empty:
        unknowns = _undefined(call, defined)
        if len(unknowns) == 1 and unknowns[0].unit != "rad":  # the result of an angle has to say that it is in rad
            return unknowns[0].s
        raise LawError(f"law({law.name}) has a value for every symbol.", f"Say which one to calculate: law({law.name}, {law.symbols[0].s}, ...).")
    missing = ", ".join(map(str, empty))
    raise LawError(
        f"law({law.name}) needs to know what to calculate, and the other values. Without a value: {missing}.",
        _ask_for(law, [s for s in empty if s.hint]),
    )


def hints(symbols: Sequence[Symbol]) -> str:
    return "".join(f" {sym.hint}." for sym in symbols if sym.hint)


def _ask_for(law: Law, symbols: Sequence[Symbol]) -> str:
    return f"Write {USAGE} with symbols of {law.name}: {law.names}.{hints(symbols)}"


def check_values(call: Call, wanted: str, text: str, defined: Callable[[Any], bool]) -> None:
    """Raise if the formula needs a symbol that has no value. Nothing is assumed."""
    law = call.law
    needed = needs(text)
    missing = [s for s in law.symbols if s.s in needed and s.s not in call.values and s.default is None]
    if missing:
        listed = ", ".join(map(str, missing))
        hint = _ask_for(law, missing)
        if call.fit is None and len(missing) == 1:
            hint += f" If you want {missing[0].s}, write {law.call(missing[0].s)}."
        raise LawError(f"To calculate {wanted}, {law.name} also needs {listed}.", hint)
    unknowns = [sym for sym in _undefined(call, defined) if sym.s != wanted]
    if call.fit is None and len(unknowns) == 1:
        sym = unknowns[0]
        raise LawError(
            f"{sym.s} has no value in law({law.name}), because '{call.values[sym.s].name}' is not defined.",
            f"Declare it with assert. If {sym.s} is what you want, write {law.call(sym.s)}.",
        )


def note(call: Call, wanted: str, text: str, line: Line | None = None, turned: bool = False) -> str:
    """What was calculated and when it holds, to be told with the result."""
    how = ""
    if line is not None:
        how = f", with the slope of {line.y} against {line.x}"
        if turned:
            how += " (the fit has the axes the other way round, so its slope was inverted)"
    return f"{call.law.name}: {wanted} = {text}{how}. {call.law.holds}"


def gives_angle(node: Any) -> bool:
    """Whether a call asks for an angle, which the result shows in radians."""
    if not isinstance(node, LawNode):
        return False
    try:
        call = read(node, lambda name: None)
        sym = call.law.symbol(wanted_symbol(call, lambda expr: True))
    except LawError:
        return False
    return sym is not None and sym.unit == "rad"
