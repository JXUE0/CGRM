"""First-order multi-variable Clifford dual numbers Cl(0,0,1): exact derivatives, and the uncertainty they give.

A dual number represents a value together with its exact analytical partial derivatives:
    d = val + sum_i (g_i * eps_i),   where eps_i * eps_j = 0.

One pass gives the value and every derivative in IEEE-754 float64, without finite differences. The derivatives give
the exact standard uncertainty of a formula that is linear in its inputs. A result of any other formula also carries
a ``curve``, the steps that led to it, so that ``spread.py`` can check that uncertainty and replace it where the
formula bends within the err of its inputs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from cgrm.special import digamma, gamma
from cgrm.spread import Curve, Spread, leaf, measure, rename, root_sum_squares, solve_step, step

_EPS = 2.220446049250313e-16


def source_name(key: str) -> str:
    """Declared name behind a source of uncertainty: point 3 of list x is the source ``x[3]``."""
    return key.partition("[")[0]


def _check_finite(val: float, partials: Mapping[str, float], op_name: str) -> None:
    if not math.isfinite(val):
        raise OverflowError(f"Dual '{op_name}' produced a non-finite nominal value.")
    for k, g in partials.items():
        if not math.isfinite(g):
            raise OverflowError(f"Dual '{op_name}' produced a non-finite derivative for '{k}'.")


@dataclass(frozen=True)
class DualNumber:
    """First-order multi-variable dual number in IEEE-754 float64."""

    val: float
    partials: dict[str, float] = field(default_factory=dict)
    curve: Curve | None = None  # None if the value is a linear function of its sources
    noise: float = 0.0  # rounding error so far, roughly

    @classmethod
    def const(cls, v: float) -> DualNumber:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("Dual constant must be finite.")
        return cls(val=fv, partials={})

    @classmethod
    def variable(cls, name: str, v: float) -> DualNumber:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Dual variable '{name}' must be finite.")
        return cls(val=fv, partials={name: 1.0})

    @staticmethod
    def lift(x: float | DualNumber) -> DualNumber:
        return x if isinstance(x, DualNumber) else DualNumber.const(float(x))

    @property
    def uncertain(self) -> bool:
        """Depends on something measured, even where the derivative is zero."""
        return bool(self.partials) or self.curve is not None

    @property
    def sources(self) -> set[str]:
        """Everything the value depends on."""
        return set(self.partials) if self.curve is None else set(self.partials) | self.curve.sources

    def renamed(self, names: Mapping[str, str], done: dict[int, Curve]) -> DualNumber:
        """The same value with other names for its sources; ``done`` is shared by values that share steps."""
        curve = self.curve if self.curve is None else rename(self.curve, names, done)
        return DualNumber(self.val, {names.get(k, k): g for k, g in self.partials.items()}, curve, self.noise)

    # --- How a result remembers where it comes from ---

    def _node(self) -> Curve | float:
        if self.curve is not None:
            return self.curve
        return leaf(self.val, self.partials) if self.partials else self.val

    def _chain(self, val: float, slope: float, op: str) -> DualNumber:
        """Result of the function ``op`` with value ``val`` and derivative ``slope`` at this point."""
        partials = {k: d for k, g in self.partials.items() if (d := slope * g) != 0.0}
        _check_finite(val, partials, op)
        if not self.uncertain:
            return DualNumber(val)
        return DualNumber(val, partials, step(op, [self._node()]), abs(slope) * self.noise + _EPS * abs(val))

    def _join(self, b: DualNumber, val: float, da: float, db: float, op: str) -> DualNumber:
        """Result of an operator on two numbers, with its derivative with respect to each of them."""
        partials: dict[str, float] = {}
        for k in self.partials.keys() | b.partials.keys():
            g = da * self.partials.get(k, 0.0) + db * b.partials.get(k, 0.0)
            if g != 0.0:
                partials[k] = g
        _check_finite(val, partials, op)
        curve = None
        if self.uncertain or b.uncertain:
            curve = step(op, [self._node(), b._node()])
        return DualNumber(val, partials, curve, abs(da) * self.noise + abs(db) * b.noise + _EPS * abs(val))

    @staticmethod
    def combine(val: float, coeffs: Sequence[float], items: Sequence[DualNumber], op: str = "sum") -> DualNumber:
        """``val`` as a linear combination of ``items``, up to a constant."""
        terms: dict[str, list[float]] = {}
        for c, x in zip(coeffs, items):
            for k, g in x.partials.items():
                terms.setdefault(k, []).append(c * g)
        partials = {k: total for k, t in terms.items() if (total := t[0] if len(t) == 1 else math.fsum(t)) != 0.0}
        _check_finite(val, partials, op)
        curve = None
        bent = [(c, x) for c, x in zip(coeffs, items) if x.curve is not None and c != 0.0]
        if bent:
            parts: list[Curve | float] = [x.curve for _, x in bent if x.curve is not None]
            factors = [c for c, _ in bent]
            straight = DualNumber.combine(0.0, *_unzip([(c, x) for c, x in zip(coeffs, items) if x.curve is None]))
            if straight.partials:
                parts.append(leaf(0.0, straight.partials))
                factors.append(1.0)
            nominal = math.fsum(c * x.val for c, x in bent)
            curve = step("linear", parts, tuple(factors), val - nominal)
        noise = sum(abs(c) * x.noise for c, x in zip(coeffs, items)) + _EPS * abs(val)
        return DualNumber(val, partials, curve, noise)

    # --- Unary operations ---

    def neg(self) -> DualNumber:
        return self.scale(-1.0, -self.val, "neg")

    def scale(self, factor: float, val: float, op: str) -> DualNumber:
        """Product with a number without uncertainty; ``val`` is the product, rounded once."""
        partials = {k: d for k, g in self.partials.items() if (d := factor * g) != 0.0}
        _check_finite(val, partials, op)
        curve = None
        if self.curve is not None and factor != 0.0:
            curve = step("linear", [self.curve], (factor,), val - factor * self.val)
        return DualNumber(val, partials, curve, abs(factor) * self.noise + _EPS * abs(val))

    def abs(self) -> DualNumber:
        # At 0 the slope is -1 on one side and 1 on the other, and 0 on average.
        return self._chain(abs(self.val), math.copysign(1.0, self.val) if self.val else 0.0, "abs")

    def inv(self) -> DualNumber:
        if self.val == 0.0:
            raise ZeroDivisionError("Division by zero in inv(0).")
        return DualNumber(1.0)._join(self, 1.0 / self.val, 0.0, -1.0 / (self.val * self.val), "div")

    def _edge(self, val: float, op: str, message: str) -> DualNumber:
        """Value where the derivative is infinite. It has no uncertainty unless the argument stays on one side."""
        if self.partials:
            raise ValueError(message)
        return self._chain(val, 0.0, op)

    def sqrt(self) -> DualNumber:
        if self.val < 0.0:
            raise ValueError("sqrt() requires a non-negative operand.")
        if self.val == 0.0:
            return self._edge(0.0, "sqrt", "sqrt() derivative is infinite at 0 for uncertain values.")
        val = math.sqrt(self.val)
        return self._chain(val, 0.5 / val, "sqrt")

    def sin(self) -> DualNumber:
        return self._chain(math.sin(self.val), math.cos(self.val), "sin")

    def cos(self) -> DualNumber:
        return self._chain(math.cos(self.val), -math.sin(self.val), "cos")

    def exp(self) -> DualNumber:
        val = math.exp(self.val)
        return self._chain(val, val, "exp")

    def log(self) -> DualNumber:
        if self.val <= 0.0:
            raise ValueError("log() requires a strictly positive operand.")
        return self._chain(math.log(self.val), 1.0 / self.val, "log")

    def tan(self) -> DualNumber:
        c = math.cos(self.val)
        if abs(c) < 1e-15:
            raise ValueError("tan() singularity near pi/2 + k*pi.")
        return self._chain(math.tan(self.val), 1.0 / (c * c), "tan")

    def log10(self) -> DualNumber:
        if self.val <= 0.0:
            raise ValueError("log10() requires a strictly positive operand.")
        return self._chain(math.log10(self.val), 1.0 / (self.val * math.log(10.0)), "log10")

    def _inverse_sine(self, val: float, sign: float, op: str) -> DualNumber:
        if abs(self.val) == 1.0:
            return self._edge(val, op, f"{op}() derivative is infinite at -1 and 1 for uncertain values.")
        return self._chain(val, sign / math.sqrt((1.0 - self.val) * (1.0 + self.val)), op)

    def _require_unit_interval(self, op_name: str) -> None:
        if abs(self.val) > 1.0:
            raise ValueError(f"{op_name}() requires an operand between -1 and 1, got {self.val}.")

    def asin(self) -> DualNumber:
        self._require_unit_interval("asin")
        return self._inverse_sine(math.asin(self.val), 1.0, "asin")

    def acos(self) -> DualNumber:
        self._require_unit_interval("acos")
        return self._inverse_sine(math.acos(self.val), -1.0, "acos")

    def atan(self) -> DualNumber:
        h = math.hypot(1.0, self.val)
        return self._chain(math.atan(self.val), 1.0 / h / h, "atan")

    def sinh(self) -> DualNumber:
        return self._chain(math.sinh(self.val), math.cosh(self.val), "sinh")

    def cosh(self) -> DualNumber:
        return self._chain(math.cosh(self.val), math.sinh(self.val), "cosh")

    def tanh(self) -> DualNumber:
        sech = 1.0 / math.cosh(self.val) if abs(self.val) < 700.0 else 0.0
        return self._chain(math.tanh(self.val), sech * sech, "tanh")

    def asinh(self) -> DualNumber:
        return self._chain(math.asinh(self.val), 1.0 / math.hypot(1.0, self.val), "asinh")

    def acosh(self) -> DualNumber:
        if self.val < 1.0:
            raise ValueError(f"acosh() requires an operand of at least 1, got {self.val}.")
        if self.val == 1.0:
            return self._edge(0.0, "acosh", "acosh() derivative is infinite at 1 for uncertain values.")
        return self._chain(math.acosh(self.val), 1.0 / (math.sqrt(self.val - 1.0) * math.sqrt(self.val + 1.0)), "acosh")

    def atanh(self) -> DualNumber:
        if abs(self.val) >= 1.0:
            raise ValueError(f"atanh() requires an operand strictly between -1 and 1, got {self.val}.")
        return self._chain(math.atanh(self.val), 1.0 / ((1.0 - self.val) * (1.0 + self.val)), "atanh")

    def gamma(self) -> DualNumber:
        val = gamma(self.val)
        return self._chain(val, val * digamma(self.val) if self.uncertain else 0.0, "gamma")

    def _gaussian_slope(self) -> float:
        return 2.0 / math.sqrt(math.pi) * math.exp(-self.val * self.val)

    def erf(self) -> DualNumber:
        return self._chain(math.erf(self.val), self._gaussian_slope(), "erf")

    def erfc(self) -> DualNumber:
        return self._chain(math.erfc(self.val), -self._gaussian_slope(), "erfc")

    # --- Binary operations ---

    def _plus(self, b: DualNumber, sign: float, op: str) -> DualNumber:
        val = self.val + sign * b.val
        if self.curve is not None or b.curve is not None:
            return DualNumber.combine(val, [1.0, sign], [self, b], op)
        partials = dict(self.partials)
        for k, g in b.partials.items():
            total = partials.get(k, 0.0) + sign * g
            if total != 0.0:
                partials[k] = total
            else:
                partials.pop(k, None)
        _check_finite(val, partials, op)
        return DualNumber(val, partials, None, self.noise + b.noise + _EPS * abs(val))

    def atan2(self, other: float | DualNumber) -> DualNumber:
        """Angle of the point (x=other, y=self), in radians from -pi to pi."""
        b = DualNumber.lift(other)
        if self.val == 0.0 and b.val == 0.0:
            raise ValueError("atan2(0, 0) has no defined angle.")
        h = math.hypot(self.val, b.val)
        return self._join(b, math.atan2(self.val, b.val), b.val / h / h, -(self.val / h / h), "atan2")

    def _pick(self, other: float | DualNumber, op_name: str, take_self: bool) -> DualNumber:
        b = DualNumber.lift(other)
        if self.val == b.val and self.partials != b.partials:
            return self._join(b, self.val, 0.5, 0.5, op_name)  # the slope is that of one or the other
        return self._join(b, self.val if take_self else b.val, float(take_self), float(not take_self), op_name)

    def min(self, other: float | DualNumber) -> DualNumber:
        return self._pick(other, "min", self.val <= DualNumber.lift(other).val)

    def max(self, other: float | DualNumber) -> DualNumber:
        return self._pick(other, "max", self.val >= DualNumber.lift(other).val)

    def add(self, other: float | DualNumber) -> DualNumber:
        return self._plus(DualNumber.lift(other), 1.0, "add")

    def sub(self, other: float | DualNumber) -> DualNumber:
        return self._plus(DualNumber.lift(other), -1.0, "sub")

    def mul(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        val = self.val * b.val
        if not b.uncertain:
            return self.scale(b.val, val, "mul")
        if not self.uncertain:
            return b.scale(self.val, val, "mul")
        return self._join(b, val, b.val, self.val, "mul")

    def div(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        if b.val == 0.0:
            raise ZeroDivisionError("Division by zero.")
        val = self.val / b.val
        if not b.uncertain:
            return self.scale(1.0 / b.val, val, "div")
        return self._join(b, val, 1.0 / b.val, -val / b.val, "div")

    def pow(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        try:
            val = self.val ** b.val
        except (OverflowError, ZeroDivisionError):
            val = math.inf
        if isinstance(val, complex) or not math.isfinite(val):
            raise ValueError("Power operation produced a complex or non-finite value.")
        val = float(val)

        if not b.uncertain:
            # Constant exponent: d/dx (a^c) = c * a^(c-1) * da/dx
            if b.val == 0.0 or not self.uncertain:
                return DualNumber(val)
            if b.val == 1.0:
                return self
            if self.val == 0.0:
                if b.val < 1.0:
                    if self.partials:
                        raise ValueError("Derivative of 0^c is undefined for c < 1.")
                slope = 0.0
            else:
                power = self.val ** (b.val - 1.0)
                slope = math.inf if isinstance(power, complex) else b.val * power
            return self._join(b, val, slope, 0.0, "pow")

        # Variable exponent: d/dx (a^b) = a^b * (b/a * da/dx + ln(a) * db/dx)
        if self.val <= 0.0:
            raise ValueError("Uncertain exponent requires a strictly positive base.")
        return self._join(b, val, val * (b.val / self.val), val * math.log(self.val), "pow")

    @staticmethod
    def of_list(op: str, val: float, slopes: Sequence[float], items: Sequence[DualNumber], divisor: float = 0.0) -> DualNumber:
        """Function of a whole list, such as the median, with its derivative with respect to each point."""
        flat = DualNumber.combine(val, slopes, items, op)
        if not any(x.uncertain for x in items):
            return flat
        return DualNumber(val, flat.partials, step(op, [x._node() for x in items], (), divisor), flat.noise)

    @staticmethod
    def root(key: str, at: float, residual: DualNumber) -> DualNumber:
        """Solution of ``residual`` = 0 for the variable ``key``: dx/dp = -(df/dp) / (df/dx)."""
        others = {k: g for k, g in residual.partials.items() if k != key}
        if not residual.sources - {key}:
            return DualNumber(at)
        slope = residual.partials.get(key, 0.0)
        if slope == 0.0:
            raise ValueError("solve() cannot propagate uncertainty: zero derivative at the root.")
        partials = {k: -g / slope for k, g in others.items()}
        _check_finite(at, partials, "solve")
        curve = residual.curve and solve_step(key, at, partials, slope, residual.curve)
        return DualNumber(at, partials, curve, residual.noise / abs(slope) + 4.0 * _EPS * abs(at))

    # --- Error Theory propagation summary ---

    def first_order(self, sigmas: Mapping[str, float]) -> float:
        """Root sum of squares of derivative times err: exact for a linear formula."""
        return math.hypot(*(g * sigmas.get(k, 0.0) for k, g in self.partials.items()))

    def spread(self, sigmas: Mapping[str, float], results: int = 1) -> Spread | None:
        """The spread of the result where the first-order uncertainty does not describe it, or None.

        ``results`` is how many results share the work allowed.
        """
        if self.curve is None:
            return None
        return measure(self.curve, self.val, self.partials, sigmas, self.noise, source_name, results)

    def propagate_uncertainty(self, sigmas: Mapping[str, float], results: int = 1) -> dict[str, object]:
        """Standard uncertainty, worst case and what each variable adds to it.

        They are first-order, and exact for a linear formula. Where the formula bends within the err of its inputs
        they come from its spread, and ``nonlinear`` says so. Raises ValueError if the result has no useful err.

        The points of a list share one entry of the budget and are left out of ``partials``.
        """
        budget: dict[str, float] = {}
        contribs: list[float] = []
        err_max: float | None = 0.0
        for var, deriv in sorted(self.partials.items()):
            contrib = abs(deriv * float(sigmas.get(var, 0.0)))
            name = source_name(var)
            budget[name] = math.hypot(budget[name], contrib) if name in budget else contrib
            contribs.append(contrib)
            err_max += contrib
        err_rss = root_sum_squares(contribs)
        out: dict[str, object] = {}
        try:
            found = self.spread(sigmas, results)
        except OverflowError:
            out["unchecked"] = True
            found = None
        if found is not None:
            err_rss, err_max, budget = found.err, found.err_max, found.budget
            nonlinear: dict[str, object] = {"interval_95": list(found.interval)}
            if not found.heavy:
                nonlinear["mean"] = found.mean
            out["nonlinear"] = nonlinear
            out["spread"] = found
        return {
            "value": self.val,
            "err_rss": err_rss,
            "err_max": err_max,
            "rel_err": (err_rss / abs(self.val)) if self.val != 0.0 else None,
            "partials": {k: g for k, g in sorted(self.partials.items()) if "[" not in k},
            "error_budget": budget,
            **out,
        }


def _unzip(pairs: list[tuple[float, DualNumber]]) -> tuple[list[float], list[DualNumber]]:
    return [c for c, _ in pairs], [x for _, x in pairs]
