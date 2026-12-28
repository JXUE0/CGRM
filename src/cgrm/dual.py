"""First-order multi-variable Clifford Dual Numbers Cl(0,0,1) for exact AD & Error Theory.

A dual number represents a value together with its exact analytical partial derivatives:
    d = val + sum_i (g_i * eps_i),   where eps_i * eps_j = 0.

This enables single-pass forward-mode automatic differentiation and exact first-order
error propagation (Gaussian quadrature RSS + worst-case linear bound + error budget)
in IEEE-754 float64 without finite-difference truncation error.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def _check_finite(val: float, partials: dict[str, float], op_name: str) -> None:
    if not math.isfinite(val):
        raise OverflowError(f"Dual '{op_name}' produced a non-finite nominal value.")
    for k, g in partials.items():
        if not math.isfinite(g):
            raise OverflowError(f"Dual '{op_name}' produced a non-finite derivative for '{k}'.")


def _clean_partials(partials: dict[str, float]) -> dict[str, float]:
    return {k: g for k, g in partials.items() if g != 0.0}


@dataclass(frozen=True)
class DualNumber:
    """First-order multi-variable dual number in IEEE-754 float64."""

    val: float
    partials: dict[str, float] = field(default_factory=dict)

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

    # --- Unary operations ---

    def neg(self) -> DualNumber:
        return DualNumber(-self.val, {k: -g for k, g in self.partials.items()})

    def abs(self) -> DualNumber:
        if self.val == 0.0 and self.partials:
            raise ValueError("abs() is not differentiable at 0 for uncertain values.")
        sign = 1.0 if self.val >= 0.0 else -1.0
        return DualNumber(abs(self.val), {k: sign * g for k, g in self.partials.items()})

    def inv(self) -> DualNumber:
        if self.val == 0.0:
            raise ZeroDivisionError("Division by zero in inv(0).")
        val = 1.0 / self.val
        scale = -1.0 / (self.val * self.val)
        partials = _clean_partials({k: scale * g for k, g in self.partials.items()})
        _check_finite(val, partials, "inv")
        return DualNumber(val, partials)

    def sqrt(self) -> DualNumber:
        if self.val < 0.0:
            raise ValueError("sqrt() requires a non-negative operand.")
        if self.val == 0.0 and self.partials:
            raise ValueError("sqrt() derivative is infinite at 0 for uncertain values.")
        val = math.sqrt(self.val)
        if val == 0.0:
            return DualNumber(0.0, {})
        scale = 0.5 / val
        partials = _clean_partials({k: scale * g for k, g in self.partials.items()})
        _check_finite(val, partials, "sqrt")
        return DualNumber(val, partials)

    def sin(self) -> DualNumber:
        val = math.sin(self.val)
        c = math.cos(self.val)
        partials = _clean_partials({k: c * g for k, g in self.partials.items()})
        _check_finite(val, partials, "sin")
        return DualNumber(val, partials)

    def cos(self) -> DualNumber:
        val = math.cos(self.val)
        ms = -math.sin(self.val)
        partials = _clean_partials({k: ms * g for k, g in self.partials.items()})
        _check_finite(val, partials, "cos")
        return DualNumber(val, partials)

    def exp(self) -> DualNumber:
        val = math.exp(self.val)
        partials = _clean_partials({k: val * g for k, g in self.partials.items()})
        _check_finite(val, partials, "exp")
        return DualNumber(val, partials)

    def log(self) -> DualNumber:
        if self.val <= 0.0:
            raise ValueError("log() requires a strictly positive operand.")
        val = math.log(self.val)
        inv_v = 1.0 / self.val
        partials = _clean_partials({k: inv_v * g for k, g in self.partials.items()})
        _check_finite(val, partials, "log")
        return DualNumber(val, partials)

    def tan(self) -> DualNumber:
        c = math.cos(self.val)
        if abs(c) < 1e-15:
            raise ValueError("tan() singularity near pi/2 + k*pi.")
        val = math.tan(self.val)
        sec2 = 1.0 / (c * c)
        partials = _clean_partials({k: sec2 * g for k, g in self.partials.items()})
        _check_finite(val, partials, "tan")
        return DualNumber(val, partials)

    def log10(self) -> DualNumber:
        if self.val <= 0.0:
            raise ValueError("log10() requires a strictly positive operand.")
        val = math.log10(self.val)
        scale = 1.0 / (self.val * math.log(10.0))
        partials = _clean_partials({k: scale * g for k, g in self.partials.items()})
        _check_finite(val, partials, "log10")
        return DualNumber(val, partials)

    # --- Binary operations ---

    def add(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        val = self.val + b.val
        keys = set(self.partials) | set(b.partials)
        partials = _clean_partials({k: self.partials.get(k, 0.0) + b.partials.get(k, 0.0) for k in keys})
        _check_finite(val, partials, "add")
        return DualNumber(val, partials)

    def sub(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        val = self.val - b.val
        keys = set(self.partials) | set(b.partials)
        partials = _clean_partials({k: self.partials.get(k, 0.0) - b.partials.get(k, 0.0) for k in keys})
        _check_finite(val, partials, "sub")
        return DualNumber(val, partials)

    def mul(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        val = self.val * b.val
        keys = set(self.partials) | set(b.partials)
        partials = _clean_partials({
            k: b.val * self.partials.get(k, 0.0) + self.val * b.partials.get(k, 0.0)
            for k in keys
        })
        _check_finite(val, partials, "mul")
        return DualNumber(val, partials)

    def div(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        if b.val == 0.0:
            raise ZeroDivisionError("Division by zero.")
        val = self.val / b.val
        denom = b.val * b.val
        keys = set(self.partials) | set(b.partials)
        partials = _clean_partials({
            k: (self.partials.get(k, 0.0) * b.val - self.val * b.partials.get(k, 0.0)) / denom
            for k in keys
        })
        _check_finite(val, partials, "div")
        return DualNumber(val, partials)

    def pow(self, other: float | DualNumber) -> DualNumber:
        b = DualNumber.lift(other)
        val = self.val ** b.val
        if isinstance(val, complex) or not math.isfinite(val):
            raise ValueError("Power operation produced a complex or non-finite value.")
        val = float(val)

        if not b.partials:
            # Constant exponent: d/dx (a^c) = c * a^(c-1) * da/dx
            if b.val == 0.0:
                return DualNumber(val, {})
            if self.val == 0.0 and b.val < 1.0 and self.partials:
                raise ValueError("Derivative of 0^c is undefined for c < 1.")
            coeff = b.val * (self.val ** (b.val - 1.0)) if self.val != 0.0 else (1.0 if b.val == 1.0 else 0.0)
            if isinstance(coeff, complex) or not math.isfinite(coeff):
                raise ValueError("Power derivative produced a complex or non-finite value.")
            partials = _clean_partials({k: float(coeff) * g for k, g in self.partials.items()})
            _check_finite(val, partials, "pow")
            return DualNumber(val, partials)

        # Variable exponent: d/dx (a^b) = a^b * (b/a * da/dx + ln(a) * db/dx)
        if self.val <= 0.0:
            raise ValueError("Uncertain exponent requires a strictly positive base.")
        ln_a = math.log(self.val)
        keys = set(self.partials) | set(b.partials)
        partials = _clean_partials({
            k: val * ((b.val / self.val) * self.partials.get(k, 0.0) + ln_a * b.partials.get(k, 0.0))
            for k in keys
        })
        _check_finite(val, partials, "pow")
        return DualNumber(val, partials)

    # --- Error Theory propagation summary ---

    def propagate_uncertainty(self, sigmas: dict[str, float]) -> dict[str, object]:
        """Compute exact first-order RSS error, worst-case linear bound, and per-variable error budget."""
        budget: dict[str, float] = {}
        rss_sq = 0.0
        err_max = 0.0
        for var, deriv in sorted(self.partials.items()):
            s = float(sigmas.get(var, 0.0))
            contrib = abs(deriv * s)
            budget[var] = contrib
            rss_sq += contrib * contrib
            err_max += contrib

        err_rss = math.sqrt(rss_sq)
        rel_err = (err_rss / abs(self.val)) if self.val != 0.0 else None
        return {
            "value": self.val,
            "err_rss": err_rss,
            "err_max": err_max,
            "rel_err": rel_err,
            "partials": dict(sorted(self.partials.items())),
            "error_budget": budget,
        }
