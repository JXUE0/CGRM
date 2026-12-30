"""Special functions in float64 that the standard library does not provide.

``cgrm-rs/src/special.rs`` implements the same functions, plus the ones Rust's standard library lacks.
"""
from __future__ import annotations

import math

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
