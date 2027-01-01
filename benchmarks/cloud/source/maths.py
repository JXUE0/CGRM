"""Plain numerical tools for the right answers. Nothing here uses CGRM."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable

Fn = Callable[[float], float]


def simpson(f: Fn, a: float, b: float, n: int = 20000) -> float:
    h = (b - a) / n
    return h / 3 * (f(a) + f(b) + 4 * math.fsum(f(a + h * i) for i in range(1, n, 2))
                    + 2 * math.fsum(f(a + h * i) for i in range(2, n, 2)))


def bisect(f: Fn, a: float, b: float) -> float:
    fa = f(a)
    assert fa * f(b) < 0, "no sign change"
    for _ in range(200):
        m = (a + b) / 2
        if (f(m) > 0) == (fa > 0):
            a = m
        else:
            b = m
    return (a + b) / 2


def mean(x: list[float]) -> float:
    return math.fsum(x) / len(x)


def variance(x: list[float]) -> float:
    m = mean(x)
    return math.fsum((v - m) ** 2 for v in x) / (len(x) - 1)


def line(x: list[float], y: list[float], err: list[float] | None = None) -> dict[str, float]:
    """Weighted least squares. The standard errors come from `err`, or from the scatter without it."""
    w = [1 / e**2 for e in err] if err else [1.0] * len(x)
    s, sx, sy = math.fsum(w), math.fsum(a * b for a, b in zip(w, x)), math.fsum(a * b for a, b in zip(w, y))
    sxx = math.fsum(a * b * b for a, b in zip(w, x))
    sxy = math.fsum(a * b * c for a, b, c in zip(w, x, y))
    d = s * sxx - sx**2
    slope, icept = (s * sxy - sx * sy) / d, (sxx * sy - sx * sxy) / d
    scale = 1.0 if err else math.fsum((b - icept - slope * a) ** 2 for a, b in zip(x, y)) / (len(x) - 2)
    return {"slope": slope, "intercept": icept, "slope_err": math.sqrt(scale * s / d),
            "intercept_err": math.sqrt(scale * sxx / d)}


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with pivoting."""
    m = [row[:] + [v] for row, v in zip(a, b)]
    n = len(b)
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                k = m[r][i] / m[i][i]
                m[r] = [u - k * v for u, v in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def poly(x: list[float], y: list[float], degree: int) -> list[float]:
    """Coefficients from the constant up, by least squares."""
    p = range(degree + 1)
    return solve([[math.fsum(v ** (i + j) for v in x) for j in p] for i in p],
                 [math.fsum(w * v**i for v, w in zip(x, y)) for i in p])


def curve(f: Callable[..., float], x: list[float], y: list[float], start: list[float]) -> list[float]:
    """Least squares on y for f(x, *p), by Gauss-Newton with numerical slopes."""
    p = start[:]
    cost = lambda q: math.fsum((w - f(v, *q)) ** 2 for v, w in zip(x, y))
    for _ in range(500):
        jac = []
        for i, q in enumerate(p):
            h = 1e-6 * max(abs(q), 1e-6)
            up, down = p[:], p[:]
            up[i], down[i] = q + h, q - h
            jac.append([(f(v, *up) - f(v, *down)) / (2 * h) for v in x])
        r = [w - f(v, *p) for v, w in zip(x, y)]
        step = solve([[math.fsum(a * b for a, b in zip(u, v)) for v in jac] for u in jac],
                     [math.fsum(a * b for a, b in zip(u, r)) for u in jac])
        k = 1.0
        while cost([a + k * s for a, s in zip(p, step)]) > cost(p) and k > 1e-9:
            k /= 2
        p = [a + k * s for a, s in zip(p, step)]
        if all(abs(k * s) < 1e-12 * max(1e-12, abs(a)) for a, s in zip(p, step)):
            break
    return p


def t_tail(t: float, dof: float) -> float:
    """Two-sided p-value of Student's t."""
    c = math.exp(math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2)) / math.sqrt(dof * math.pi)
    # u = 1/s brings the tail, which has no end, to the range 0 to 1/t.
    pdf = lambda s: c * (1 + s * s / dof) ** (-(dof + 1) / 2)
    return 2 * simpson(lambda u: pdf(1 / u) / u**2 if u else 0.0, 0.0, 1 / abs(t))


def f_tail(f: float, d1: int, d2: int) -> float:
    c = math.exp(math.lgamma((d1 + d2) / 2) - math.lgamma(d1 / 2) - math.lgamma(d2 / 2)) * (d1 / d2) ** (d1 / 2)
    pdf = lambda s: c * s ** (d1 / 2 - 1) * (1 + d1 * s / d2) ** (-(d1 + d2) / 2)
    return simpson(lambda u: pdf(1 / u) / u**2 if u else 0.0, 0.0, 1 / f)


def chi2_tail(x: float, dof: int) -> float:
    c = 1 / (2 ** (dof / 2) * math.gamma(dof / 2))
    return simpson(lambda s: c * s ** (dof / 2 - 1) * math.exp(-s / 2), x, x + 200)


def rss(f: Callable[..., float], values: Iterable[tuple[float, float]]) -> float:
    """First-order combined standard uncertainty, with numerical derivatives."""
    pairs = list(values)
    at = [v for v, _ in pairs]
    total = 0.0
    for i, (v, e) in enumerate(pairs):
        h = 1e-6 * abs(v)
        up, down = at[:], at[:]
        up[i], down[i] = v + h, v - h
        total += ((f(*up) - f(*down)) / (2 * h) * e) ** 2
    return math.sqrt(total)
