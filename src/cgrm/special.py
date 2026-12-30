"""Special functions in float64 that the standard library does not provide.

``cgrm-rs/src/special.rs`` implements the same functions, plus the ones Rust's standard library lacks.
"""
from __future__ import annotations

import math
from collections.abc import Callable

# B(2n) / 2n for n = 1..8, the coefficients of the asymptotic series of digamma.
_DIGAMMA_SERIES = (1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760, 1 / 12, -3617 / 8160)


def gamma(x: float) -> float:
    """Gamma function: gamma(n + 1) = n! for a whole number n."""
    if x <= 0.0 and x == math.floor(x):
        raise ValueError("gamma() is not defined at 0 or at negative integers.")
    try:
        return math.gamma(x)
    except OverflowError:
        raise ValueError("gamma() overflows float64 above 171.62.") from None


def digamma(x: float) -> float:
    """Logarithmic derivative of gamma, which carries the uncertainty of gamma's argument."""
    if x <= 0.0:
        distance = x - round(x)
        if distance == 0.0:
            raise ValueError("digamma() is not defined at 0 or at negative integers.")
        return digamma(1.0 - x) - math.pi / math.tan(math.pi * distance)
    shift = 0.0
    while x < 12.0:
        shift += 1.0 / x
        x += 1.0
    inv_sq = 1.0 / (x * x)
    tail = 0.0
    for coeff in reversed(_DIGAMMA_SERIES):
        tail = inv_sq * (coeff + tail)
    return math.log(x) - 0.5 / x - tail - shift


# --- Tail probabilities of the t, F and chi-square distributions ---

_FRACTION_TERMS = 100_000


def _continued_fraction(b0: float, terms: Callable[[int], tuple[float, float]]) -> float:
    """b0 + a1/(b1 + a2/(b2 + ...)) by the modified Lentz method; terms(n) returns (a_n, b_n)."""
    tiny = 1e-300
    f = b0 or tiny
    c, d = f, 0.0
    for n in range(1, _FRACTION_TERMS):
        a, b = terms(n)
        d = 1.0 / ((b + a * d) or tiny)
        c = (b + a / c) or tiny
        f *= c * d
        if abs(c * d - 1.0) < 1e-16 * 4:
            return f
    raise ValueError("A probability did not converge.")


def beta_fraction(a: float, b: float, x: float, y: float) -> float:
    """Regularized incomplete beta function I_x(a, b), with y = 1 - x given apart to keep its digits."""
    if x <= 0.0:
        return 0.0
    if y <= 0.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - beta_fraction(b, a, y, x)

    def terms(n: int) -> tuple[float, float]:
        m = n // 2
        if n % 2 == 0:
            return m * (b - m) * x / ((a + 2 * m - 1.0) * (a + 2 * m)), 1.0
        return -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1.0)), 1.0

    ln_x = math.log(x) if x < 0.5 else math.log1p(-y)
    ln_y = math.log(y) if y < 0.5 else math.log1p(-x)
    front = a * ln_x + b * ln_y + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return math.exp(front) / a / _continued_fraction(1.0, terms)


def t_two_sided(t: float, df: float) -> float:
    """Probability of a Student t at least this far from zero, on either side."""
    r = t / math.sqrt(df)
    if abs(r) > 1e150:
        return 0.0
    return beta_fraction(0.5 * df, 0.5, 1.0 / (1.0 + r * r), r * r / (1.0 + r * r))


def f_upper(f: float, df1: float, df2: float) -> float:
    """Probability of an F ratio at least this large."""
    r = f * df1 / df2
    if r > 1e300:
        return 0.0
    return beta_fraction(0.5 * df2, 0.5 * df1, 1.0 / (1.0 + r), r / (1.0 + r))


def chi2_upper(chi2: float, df: float) -> float:
    """Probability of a chi-square at least this large."""
    a, x = 0.5 * df, 0.5 * chi2
    if x <= 0.0:
        return 1.0
    front = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1.0:
        term = total = 1.0 / a
        n = a
        while term > 1e-17 * total:
            n += 1.0
            term *= x / n
            total += term
        return 1.0 - front * total
    if front == 0.0:
        return 0.0
    return front / _continued_fraction(x + 1.0 - a, lambda n: (-n * (n - a), x + 2 * n + 1.0 - a))
