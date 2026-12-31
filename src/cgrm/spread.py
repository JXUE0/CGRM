"""Uncertainty of results that are not a straight line in their inputs.

The derivatives of ``dual.py`` give the exact standard uncertainty of a linear formula. For any other formula they
are an approximation, and it can fail: the derivative of x**2 at 0 is zero, but x = 0 ± 0.5 does not give 0 ± 0.
So a result that is not linear also remembers how it was computed, as a small graph of ``Curve`` nodes. This module
recomputes that graph over the range of the inputs and compares the spread with the first-order value.

It is the validation of clause 8 of the GUM's Supplement 1 (JCGM 101:2008): each input gets a normal distribution
with its value and its err (6.4.7), inputs are independent, and the first-order value stands where both agree. The
points come from a lattice instead of random numbers, so the same commands always give the same digits, and only the
part that is not linear is estimated from them.

``cgrm-rs/src/spread.rs`` follows the same steps.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist

import numpy as np

# Points of the first look, and of the full calculation from the most to the fewest; each with its lattice multiplier.
_FIRST_LOOK = (251, 79)
_SIZES = ((16381, 8595), (4093, 1689), (1021, 477))
_LATTICE_INPUTS = 16  # inputs after these get a fixed shuffle instead of the lattice
_WORK = 4_000_000  # node evaluations allowed for one pass of the full calculation
_TOTAL_WORK = 100_000_000  # and for all the passes of a command, which share it
_MAX_NODES = 200_000

# The first-order err stands if the full one is within this share of it (two significant digits, JCGM 101 7.9.2).
_AGREE = 0.01
_AGREE_FIRST_LOOK = 0.003
# Share of the range of the inputs where the formula may have no value; more if one err away from each input it has one.
_MAX_UNDEFINED = 0.05
_MAX_UNDEFINED_ANYWAY = 0.8
_MAX_BUDGET = 32
_SOLVE_STEPS = 60


@dataclass(frozen=True, slots=True, eq=False)
class Curve:
    """One step of a calculation that is not linear in its inputs.

    ``args`` are earlier steps or plain numbers. ``coeffs`` holds the factors of a linear combination, or, for a
    linear leaf, the derivative with respect to each input.
    """

    op: str
    args: tuple[Curve | float, ...]
    sources: frozenset[str]
    offset: float = 0.0
    coeffs: tuple[tuple[str, float], ...] | tuple[float, ...] = ()
    key: str = ""  # the unknown of solve()


# Stands for the steps of an intermediate value that nobody will ask about.
DRAFT = Curve("draft", (), frozenset())


@dataclass(frozen=True)
class Spread:
    """What a formula gives over the range of its inputs."""

    err: float
    mean: float
    interval: tuple[float, float]  # holds 95% of the results, with 2.5% on each side
    err_max: float | None  # largest change with every input within one err; None if it has no limit
    budget: dict[str, float]
    undefined: float  # share of the range of the inputs without a result
    heavy: bool  # a few extreme results decide the standard deviation, so ``err`` is half of the central 68%


def leaf(val: float, partials: Mapping[str, float]) -> Curve:
    return Curve("leaf", (), frozenset(partials), val, tuple(sorted(partials.items())))


def step(op: str, args: Sequence[Curve | float], coeffs: tuple[float, ...] = (), offset: float = 0.0) -> Curve:
    known = [a.sources for a in args if isinstance(a, Curve)]
    sources = known[0]
    for other in known[1:]:
        if not other <= sources:
            sources = sources | other
    return Curve(op, tuple(args), sources, offset, coeffs)


def solve_step(key: str, root: float, partials: Mapping[str, float], slope: float, residual: Curve) -> Curve:
    """Root of ``residual`` in the input ``key``, near ``root``."""
    return Curve("solve", (residual, slope), residual.sources - {key}, root, tuple(sorted(partials.items())), key)


def rename(curve: Curve, names: Mapping[str, str], done: dict[int, Curve]) -> Curve:
    """The same calculation with other names for its inputs. ``done`` keeps shared steps shared."""
    if not curve.sources & names.keys():
        return curve
    for node in _in_order(curve):
        if id(node) in done:
            continue
        if not node.sources & names.keys():
            done[id(node)] = node
            continue
        coeffs = node.coeffs
        if node.op in ("leaf", "solve"):
            coeffs = tuple(sorted((names.get(k, k), g) for k, g in node.coeffs))
        args = tuple(done[id(a)] if isinstance(a, Curve) else a for a in node.args)
        sources = frozenset(names.get(k, k) for k in node.sources)
        done[id(node)] = Curve(node.op, args, sources, node.offset, coeffs, node.key)
    return done[id(curve)]


def _in_order(root: Curve) -> list[Curve]:
    """Every step once, after the steps it needs. Without recursion, because a loop can chain thousands."""
    order: list[Curve] = []
    seen: set[int] = set()
    pending: list[tuple[Curve, bool]] = [(root, False)]
    while pending:
        node, ready = pending.pop()
        if ready:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        pending.append((node, True))
        pending.extend((a, False) for a in node.args if isinstance(a, Curve) and id(a) not in seen)
    return order


# =====================================================================
# Recomputing the graph on many points at once
# =====================================================================


def _each(function: Callable[[float], float]) -> Callable[[np.ndarray], np.ndarray]:
    def one(x: float) -> float:
        try:
            return function(x)
        except (ValueError, OverflowError):
            return math.nan

    return lambda x: np.fromiter((one(v) for v in x.tolist()), np.float64, len(x))


_FUNCTIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "abs": np.abs, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log,
    "log10": np.log10, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh,
    "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "gamma": _each(math.gamma), "erf": _each(math.erf), "erfc": _each(math.erfc),
}

def _crosses(x: np.ndarray) -> bool:
    return bool(np.any(x > 0.0)) and bool(np.any(x < 0.0))


class _Run:
    """One pass over n points. ``inputs`` holds the distance of each input from its value."""

    def __init__(self, inputs: dict[str, np.ndarray], n: int, known: dict[int, np.ndarray] | None = None):
        self.inputs = inputs
        self.n = n
        self.known = known if known is not None else {}
        self.pole = False  # some points lie on each side of a value where the result is infinite
        self.last_pole = False

    def result(self, root: Curve) -> np.ndarray:
        """The result at each point; a point without a result is not finite."""
        order = _in_order(root)
        uses = Counter(id(a) for node in order for a in node.args if isinstance(a, Curve))
        for node in order:
            if id(node) not in self.known:
                self.known[id(node)] = self._apply(node)
            # A double integral has thousands of steps, so the values that no step needs any more are dropped.
            for a in node.args:
                if isinstance(a, Curve):
                    uses[id(a)] -= 1
                    if uses[id(a)] == 0:
                        self.known.pop(id(a), None)
        return self.known[id(root)]

    def _line(self, offset: float, terms: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
        y = np.full(self.n, offset)
        for c, x in terms:
            y = y + c * x
        return y

    def _apply(self, node: Curve) -> np.ndarray:
        op = node.op
        if op == "leaf":
            return self._line(node.offset, [(g, self.inputs[k]) for k, g in node.coeffs if k in self.inputs])
        if op == "solve":
            return self._solve(node)
        args = [self.known[id(a)] if isinstance(a, Curve) else np.full(self.n, a) for a in node.args]
        if op == "linear":
            return self._line(node.offset, list(zip(node.coeffs, args)))
        if op == "mul":
            return args[0] * args[1]
        if op == "div":
            self.pole = self.pole or _crosses(args[1])
            return np.where(args[1] == 0.0, np.nan, args[0] / args[1])
        if op == "pow":
            falling = bool(np.any(args[1] < 0.0))
            self.pole = self.pole or (falling and _crosses(args[0]))
            return np.where((args[0] == 0.0) & (args[1] < 0.0), np.nan, args[0] ** args[1])
        if op == "atan2":
            return np.arctan2(args[0], args[1])
        if op in ("min", "max", "median", "variance"):
            return self._of_list(op, np.array(args), node.offset)
        if op == "tan":
            turns = np.floor(args[0] / math.pi + 0.5)
            self.pole = self.pole or bool(np.any(turns != turns[0]))
        if op == "gamma":
            below = np.minimum(np.floor(args[0]), 0.0)
            self.pole = self.pole or bool(np.any(below != below[0]))
        return _FUNCTIONS[op](args[0])

    @staticmethod
    def _of_list(op: str, table: np.ndarray, divisor: float) -> np.ndarray:
        if op == "variance":
            d = table - table[0]
            return ((d - d.sum(0) / len(table)) ** 2).sum(0) / divisor
        defined = np.isfinite(table).all(0)
        y = {"min": np.min, "max": np.max, "median": np.median}[op](np.where(defined, table, 0.0), axis=0)
        return np.where(defined, y, np.nan)

    def _solve(self, node: Curve) -> np.ndarray:
        """The root at each point by the secant method, from the root that the derivatives predict."""
        residual, slope = node.args
        assert isinstance(residual, Curve) and isinstance(slope, float)
        # Steps that do not depend on the unknown keep their values from one try to the next.
        fixed: dict[int, np.ndarray] = {}
        for part in _in_order(residual):
            if node.key not in part.sources:
                if id(part) not in self.known:
                    self.known[id(part)] = self._apply(part)
                fixed[id(part)] = self.known[id(part)]

        def f(at: np.ndarray) -> np.ndarray:
            run = _Run({**self.inputs, node.key: at}, self.n, dict(fixed))
            y = run.result(residual)
            self.last_pole = run.pole
            return y

        x0 = self._line(0.0, [(g, self.inputs[k]) for k, g in node.coeffs if k in self.inputs])
        f0 = f(x0)
        size = max(abs(node.offset), float(np.max(np.abs(x0), initial=0.0)))
        goal = 1e-6 * (np.abs(f0) + abs(slope) * 1e-3 * size)
        x1 = x0 - f0 / slope
        x1 = np.where(x1 == x0, x0 + 1e-7 * size, x1)
        for _ in range(_SOLVE_STEPS):
            f1 = f(x1)
            x2 = np.where((f1 == 0.0) | (f1 == f0), x1, x1 - f1 * (x1 - x0) / (f1 - f0))
            done = np.abs(x2 - x1) <= 1e-9 * np.maximum(np.abs(node.offset + x2), 1e-6 * size)
            # A finished point stays where it is, where the secant has nothing left to divide by.
            x0, f0, x1 = np.where(done, x0, x1), np.where(done, f0, f1), np.where(done, x1, x2)
            if bool(np.all(done | ~np.isfinite(x2))):
                break
        found = done & (np.abs(f(x1)) <= goal)
        self.pole = self.pole or self.last_pole
        return np.where(found, node.offset + x1, np.nan)


# =====================================================================
# Points
# =====================================================================


@lru_cache(maxsize=8)
def _quantiles(n: int) -> np.ndarray:
    """Middle of each of n parts of the normal distribution that are equally likely."""
    normal = NormalDist()
    half = [normal.inv_cdf((2 * i + 1) / (2 * n)) for i in range(n // 2)]
    return np.array([*half, 0.0, *(-z for z in reversed(half))])


def _shuffled(n: int, which: int) -> np.ndarray:
    """A fixed order of 0..n-1 for input number ``which`` (SplitMix64)."""
    z = np.arange(1, n + 1, dtype=np.uint64) + np.uint64(which * n)
    z = z * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return np.argsort(z ^ (z >> np.uint64(31)), kind="stable")


def _points(n: int, multiplier: int, inputs: int) -> list[np.ndarray]:
    """Normal values for each input at n points, after a first point with every input at its value."""
    table = _quantiles(n)
    k = np.arange(n, dtype=np.int64)
    out, g = [], 1
    for j in range(inputs):
        order = (k * g + n // 2) % n if j < _LATTICE_INPUTS else _shuffled(n, j)
        out.append(np.concatenate(([0.0], table[order])))
        g = g * multiplier % n
    return out


def _corners(slopes: list[float]) -> list[np.ndarray]:
    """Points with every input within one err: the corners, or some of them if there are many, and each axis."""
    n = len(slopes)
    rows = [[0.0] * n, [1.0 if g >= 0.0 else -1.0 for g in slopes], [-1.0 if g >= 0.0 else 1.0 for g in slopes]]
    if n <= 10:
        rows += [[1.0 if i >> j & 1 else -1.0 for j in range(n)] for i in range(2**n)]
    for j in range(min(n, 256)):
        rows += [[s if k == j else 0.0 for k in range(n)] for s in (-1.0, -0.5, 0.5, 1.0)]
    return list(np.array(rows).T)


def _one_err_away(slopes: list[float], first: float) -> list[np.ndarray]:
    """Points where one input moves by its err, and where all move together to change the result by its err.

    Just under it, so that one count, 1 ± 1, still has a logarithm.
    """
    n = len(slopes)
    rows = [[0.0] * n]
    for s in (-0.999, 0.999):
        rows += [[s if k == j else 0.0 for k in range(n)] for j in range(n)]
        if first > 0.0:
            rows.append([s * g / first for g in slopes])
    return list(np.array(rows).T)


def _run(curve: Curve, names: list[str], sigmas: Mapping[str, float], z: list[np.ndarray]) -> tuple[np.ndarray, bool]:
    """Result at each point, and whether there are points on both sides of a pole."""
    n = len(z[0])
    block = max(64, min(n, 2_000_000 // max(1, len(_in_order(curve)))))
    parts, pole = [], False
    with np.errstate(all="ignore"):
        for lo in range(0, n, block):
            inputs = {k: sigmas[k] * v[lo : lo + block] for k, v in zip(names, z)}
            run = _Run(inputs, len(z[0][lo : lo + block]))
            parts.append(run.result(curve))
            pole = pole or run.pole
    return np.concatenate(parts), pole


# =====================================================================
# The spread of the results
# =====================================================================


def _quantile(ordered: np.ndarray, share: float) -> float:
    at = share * (len(ordered) - 1)
    lo = int(at)
    hi = min(lo + 1, len(ordered) - 1)
    return float(ordered[lo] + (at - lo) * (ordered[hi] - ordered[lo]))


def _central(ordered: np.ndarray, share: float) -> tuple[float, float]:
    return _quantile(ordered, 0.5 - 0.5 * share), _quantile(ordered, 0.5 + 0.5 * share)


_ONE_SIGMA = 0.6826894921370859


def _scale(largest: float) -> float:
    """What to divide by so that squares fit in float64: 1 unless the numbers are extreme."""
    return 1.0 if largest == 0.0 or 1e-140 < largest < 1e140 else largest


def root_sum_squares(values: Sequence[float]) -> float:
    scale = _scale(max(map(abs, values), default=0.0))
    total = 0.0
    for v in values:
        total += (v / scale) * (v / scale)
    return scale * math.sqrt(total)


def _average(y: np.ndarray) -> float:
    scale = _scale(float(np.max(np.abs(y))))
    return scale * (float((y / scale).sum()) / len(y))


def _deviation(y: np.ndarray, line: np.ndarray, first: float) -> tuple[float, bool]:
    """Standard deviation of y, and whether a few extreme values decide it.

    ``line`` is the linear part of y, whose deviation ``first`` is known exactly, so the points only have to give how
    much of it y follows and what is left.
    """
    scale = _scale(max(first, float(np.max(np.abs(y))), float(np.max(np.abs(line)))))
    y, line, first = y / scale, line / scale, first / scale
    with np.errstate(all="ignore"):
        d = y - float(y.sum()) / len(y)
        along = float((line * line).sum())
        follow = float((line * d).sum()) / along if along > 0.0 else 0.0
        rest = d - follow * line
        var = (follow * first) ** 2 + float((rest * rest).sum()) / len(d)
        total = np.sort(d * d)
        size = float(total.sum())
        few = float(total[-max(1, len(total) // 1000) :].sum())
    if not math.isfinite(var) or not math.isfinite(size):
        return math.inf, True
    return scale * math.sqrt(var), few > 0.5 * size


def measure(
    curve: Curve,
    val: float,
    partials: Mapping[str, float],
    sigmas: Mapping[str, float],
    noise: float,
    group: Callable[[str], str],
    results: int = 1,
) -> Spread | None:
    """Spread of a result, or None where the first-order uncertainty describes it.

    ``noise`` is the rounding error of the result: a smaller spread means nothing. ``group`` gives the declared name
    behind an input. ``results`` is how many results share the work allowed: the values of a list, which have no
    budget of errors. Raises ValueError where the formula has no value for much of the range of its inputs, and
    OverflowError if the calculation is too long to repeat.
    """
    names = sorted(k for k in curve.sources if sigmas.get(k, 0.0) > 0.0)
    if not names:
        return None
    slopes = [partials.get(k, 0.0) * sigmas[k] for k in names]
    first = root_sum_squares(slopes)
    cost = _cost(curve)
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(names):
        groups.setdefault(group(k), []).append(i)
    per_point = (cost + len(names)) * results
    # One more pass for each input tells how much of the err comes from it.
    itemized = results == 1 and 1 < len(groups) <= _MAX_BUDGET
    if itemized and _SIZES[-1][0] * per_point * (1 + len(groups)) <= _TOTAL_WORK:
        per_point *= 1 + len(groups)
    else:
        itemized = False
    if cost > _MAX_NODES or _FIRST_LOOK[0] * per_point > _TOTAL_WORK:
        raise OverflowError

    def look(n: int, multiplier: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], bool]:
        z = _points(n, multiplier, len(names))
        y, pole = _run(curve, names, sigmas, z)
        line = np.zeros(n + 1)
        for g, v in zip(slopes, z):
            line = line + g * v
        return y - y[0], line, z, pole

    y, line, _, pole = look(*_FIRST_LOOK)
    if not pole and bool(np.isfinite(y).all()):
        err, _ = _deviation(y[1:], line[1:], first)
        rounding = max(first, float(np.max(np.abs(y)))) <= 16.0 * noise
        if rounding or math.isfinite(err) and abs(err - first) <= _AGREE_FIRST_LOOK * max(err, first):
            return None

    most = 4093 if len(names) > _LATTICE_INPUTS else _SIZES[0][0]
    fits = (s for s in _SIZES if s[0] <= most and s[0] * (cost + len(names)) <= _WORK and s[0] * per_point <= _TOTAL_WORK)
    size = next(fits, _SIZES[-1])
    if size[0] * per_point > _TOTAL_WORK:
        raise OverflowError
    y, line, z, pole = look(*size)
    ok = np.isfinite(y)
    ok[0] = False  # the first point is not one of the results
    undefined = 1.0 - float(ok.sum()) / size[0]
    useless = undefined > _MAX_UNDEFINED_ANYWAY
    if undefined > _MAX_UNDEFINED and not useless:
        # Many inputs that seldom reach such a place add up, as in the fit of a decay down to a few counts.
        near, _ = _run(curve, names, sigmas, _one_err_away(slopes, first))
        useless = not bool(np.isfinite(near).all())
    if useless:
        raise ValueError(
            f"the formula has no result for {100.0 * undefined:.0f}% of the range that the err of its inputs covers"
        )
    if undefined > 0.0:  # part of the linear part is missing too
        err, heavy = _deviation(y[ok], np.zeros(int(ok.sum())), 0.0)
    else:
        err, heavy = _deviation(y[ok], line[ok], first)
    heavy = heavy or pole
    if undefined < 0.001 and not heavy and abs(err - first) <= _AGREE * max(err, first):
        return None
    ordered = np.sort(y[ok])
    if heavy:
        low, high = _central(ordered, _ONE_SIGMA)
        if not low <= 0.0 <= high:
            raise ValueError(
                "the err of its inputs reaches values where the result grows without limit, so it has no useful err"
            )
        err = 0.5 * high - 0.5 * low
    interval = _central(ordered, 0.95)

    near, _ = _run(curve, names, sigmas, _corners(slopes))
    err_max = float(np.max(np.abs(near - near[0]))) if bool(np.isfinite(near).all()) else None

    budget = {name: root_sum_squares([slopes[i] for i in own]) for name, own in groups.items()}
    if len(groups) == 1:
        budget = dict.fromkeys(groups, err)
    elif itemized:
        # What changes when one input stays at its value.
        for name, own in groups.items():
            still = [np.zeros_like(v) if i in own else v for i, v in enumerate(z)]
            fixed, _ = _run(curve, names, sigmas, still)
            both = ok & np.isfinite(fixed)
            change = y[both] - (fixed[both] - fixed[0])
            low, high = _central(np.sort(change), _ONE_SIGMA)
            budget[name] = 0.5 * high - 0.5 * low if heavy else _deviation(change, np.zeros(len(change)), 0.0)[0]
    mean = val + _average(y[ok])
    return Spread(
        err=err,
        mean=0.0 if abs(mean) < 1e-12 * err else mean,
        interval=(val + interval[0], val + interval[1]),
        err_max=err_max,
        budget=budget,
        undefined=undefined,
        heavy=heavy,
    )


def _cost(curve: Curve) -> int:
    """Steps to evaluate one point; solve() repeats the ones that depend on its unknown."""
    order = _in_order(curve)
    return sum(1 + len(node.args) // 8 + (10 * _cost(node.args[0]) if node.op == "solve" else 0) for node in order)
