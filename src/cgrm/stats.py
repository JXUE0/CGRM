"""Statistics and least squares on plain float64 lists, without units or commands.

``cgrm-rs/src/stats.rs`` follows the same steps. Bad input raises ValueError instead of returning a
doubtful number. The engine adds units, uncertainty and the text that goes with each result.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cgrm.special import chi2_upper, f_upper, t_two_sided

_EPS = 2.220446049250313e-16
_RANK_TOL = 1e-10
_LOST_DIGITS = 1e-7
_CURVE_MAX_STEPS = 500
_CURVE_POLISH_STEPS = 30


def _shifted(xs: Sequence[float], origin: float) -> list[float]:
    """Distances to a value close to the data, which keep digits that sums of large numbers lose."""
    return [x - origin for x in xs]


def mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def variance(xs: Sequence[float], ddof: int) -> float:
    """Sum of squared deviations over n - ddof; ddof is 1 for a sample and 0 for a whole population."""
    if len(xs) <= ddof:
        raise ValueError(f"needs at least {ddof + 1} values, got {len(xs)}.")
    d = _shifted(xs, xs[0])
    m = math.fsum(d) / len(d)
    return math.fsum((x - m) ** 2 for x in d) / (len(d) - ddof)


def _is_constant(xs: Sequence[float]) -> bool:
    """All values are equal, allowing for the rounding of a unit conversion."""
    return max(xs) - min(xs) <= 8.0 * _EPS * max(abs(x) for x in xs)


# =====================================================================
# Least squares
# =====================================================================


@dataclass(frozen=True)
class Fit:
    """Parameters p of a least-squares fit, as p = p0 + sum_k spread[.][k] * z_k.

    The z_k are independent and all have the standard deviation of one weighted residual, so ``spread``
    gives both the error of each parameter and how the parameters are correlated.
    """

    params: list[float]
    spread: list[list[float]]  # params x params
    gain: list[list[float]]  # params x points: derivative of each parameter with respect to each y
    residual_ss: float  # weighted sum of squared residuals
    df: int  # points - parameters


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(a: Sequence[float]) -> float:
    big = max((abs(x) for x in a), default=0.0)
    return big * math.sqrt(math.fsum((x / big) ** 2 for x in a)) if big > 0.0 else 0.0


def _orthonormalize(columns: list[list[float]]) -> tuple[list[list[float]], list[list[float]]] | None:
    """Gram-Schmidt, twice per column. Returns Q and the inverse of R, or None if the columns are dependent."""
    p = len(columns)
    q: list[list[float]] = []
    inverse = [[0.0] * p for _ in range(p)]
    for j, column in enumerate(columns):
        size = _norm(column)
        if size == 0.0 or not math.isfinite(size):
            return None
        v = [x / size for x in column]
        coeffs = [0.0] * j
        for _ in range(2):
            for k in range(j):
                c = _dot(q[k], v)
                coeffs[k] += c
                v = [x - c * y for x, y in zip(v, q[k])]
        rest = _norm(v)
        if rest < _RANK_TOL:
            return None
        q.append([x / rest for x in v])
        for i in range(j):
            inverse[i][j] = -math.fsum(inverse[i][k] * coeffs[k] for k in range(i, j)) / rest
        inverse[j][j] = 1.0 / rest / size
    return q, inverse


def _times(matrix: list[list[float]], v: Sequence[float]) -> list[float]:
    return [_dot(row, v) for row in matrix]


def fit_polynomial(xs: Sequence[float], ys: Sequence[float], weights: Sequence[float] | None, degree: int) -> Fit:
    """y = c0 + c1 x + ... with weights 1 / err(y). Without weights every point counts the same."""
    n, p = len(xs), degree + 1
    _check_points(n, p, weights)
    if _is_constant(xs) or len(set(xs)) < p:
        raise ValueError(f"needs at least {p} different x values.")
    w = list(weights) if weights else [1.0] * n
    # Centred and scaled to [-1, 1], where the powers of x are far from parallel.
    x0 = mean(xs)
    scale = max(abs(x - x0) for x in xs)
    y0 = mean(ys)
    u = [(x - x0) / scale for x in xs]
    columns = [[wi * ui**k for wi, ui in zip(w, u)] for k in range(p)]
    basis = _orthonormalize(columns)
    if basis is None:
        raise ValueError("the x values do not determine all the coefficients.")
    q, inverse = basis
    target = [wi * (y - y0) for wi, y in zip(w, ys)]
    local = [0.0] * p
    residuals = target
    for _ in range(2):  # the second pass removes the rounding error of the first
        step = _times(inverse, _times(q, residuals))
        local = [a + s for a, s in zip(local, step)]
        residuals = [
            math.fsum([t, *(-a * columns[k][i] for k, a in enumerate(local))]) for i, t in enumerate(target)
        ]
    # Back to powers of x: c_j = sum_k a_k C(k, j) (-x0)^(k-j) / scale^k
    back = [
        [math.comb(k, j) * (-x0) ** (k - j) / scale**k if k >= j else 0.0 for k in range(p)] for j in range(p)
    ]
    params = _times(back, local)
    params[0] = math.fsum([y0, *(b * a for b, a in zip(back[0], local))])
    spread = [[_dot(row, [inverse[i][k] for i in range(p)]) for k in range(p)] for row in back]
    # Far from x = 0 the coefficients are large and nearly cancel, which magnifies the rounding of y.
    largest_x = max(abs(x) for x in xs)
    if any(4.0 * _EPS * _norm(row) * largest_x**j * max(w) > _LOST_DIGITS for j, row in enumerate(spread)):
        raise ValueError(
            "the x values are too close together for their size, so the coefficients would lose their digits; "
            "fit against x minus a reference value, such as x - x[0]."
        )
    return _finish(params, spread, q, w, residuals, n - p)


def _check_points(n: int, p: int, weights: Sequence[float] | None) -> None:
    needed = p if weights else p + 1
    if n < needed:
        why = "" if weights else " when y has no err"
        raise ValueError(f"needs at least {needed} points for {p} parameters{why}, got {n}.")


def _finish(
    params: list[float], spread: list[list[float]], q: list[list[float]], w: Sequence[float], residuals: list[float], df: int
) -> Fit:
    p = len(params)
    gain = [[math.fsum(row[k] * q[k][i] for k in range(p)) * wi for i, wi in enumerate(w)] for row in spread]
    ss = math.fsum(r * r for r in residuals)
    if not all(math.isfinite(x) for row in (params, [ss], *spread, *gain) for x in row):
        raise ValueError("the result overflows float64.")
    return Fit(params, spread, gain, ss, df)


def r_squared(ys: Sequence[float], weights: Sequence[float] | None, residual_ss: float) -> float | None:
    """Share of the scatter of y that the fit explains; None when y does not change."""
    if _is_constant(ys):
        return None
    sq = [wi * wi for wi in weights] if weights else [1.0] * len(ys)
    total = math.fsum(sq)
    m = math.fsum(s * y for s, y in zip(sq, ys)) / total
    return max(0.0, 1.0 - residual_ss / math.fsum(s * (y - m) ** 2 for s, y in zip(sq, ys)))


class BadStep(ValueError):
    """The model cannot be evaluated at these parameters, so the fit has to try others."""


Model = Callable[[list[float]], tuple[list[float], list[list[float]]]]


def fit_curve(model: Model, start: Sequence[float], ys: Sequence[float], weights: Sequence[float] | None) -> Fit:
    """Levenberg-Marquardt least squares. ``model`` returns its values and one derivative column per parameter.
    It raises BadStep where it has no value.

    Accepted only where the residuals are orthogonal to every derivative, which is what a minimum means.
    """
    n, p = len(ys), len(start)
    _check_points(n, p, weights)
    w = list(weights) if weights else [1.0] * n
    size_y = _norm([wi * y for wi, y in zip(w, ys)])

    def evaluate(b: list[float]) -> tuple[list[float], list[list[float]], float]:
        values, columns = model(b)
        r = [wi * (y - f) for wi, y, f in zip(w, ys, values)]
        ss = math.fsum(x * x for x in r)
        if not math.isfinite(ss):
            raise BadStep("the model overflows float64.")
        return r, [[wi * g for wi, g in zip(w, column)] for column in columns], ss

    def slope(r: list[float], columns: list[list[float]]) -> tuple[float, list[float] | None]:
        """How far the residuals are from orthogonal, and the full step that would fix it."""
        basis = _orthonormalize(columns)
        if basis is None:
            return math.inf, None
        z = _times(basis[0], r)
        return _norm(z), _times(basis[1], z)

    b = [float(x) for x in start]
    try:
        r, columns, ss = evaluate(b)
    except (BadStep, OverflowError) as exc:
        raise ValueError(f"the model fails at the starting values: {exc}") from None
    for j, column in enumerate(columns):
        if _norm(column) == 0.0:
            raise ValueError(f"parameter {j + 1} does not change the model at the starting values.")

    damping = 1e-3
    for _ in range(_CURVE_MAX_STEPS):
        offset, _step = slope(r, columns)
        if offset <= 1e-4 * math.sqrt(ss) + 1e-13 * size_y:
            break
        sizes = [_norm(column) or 1.0 for column in columns]
        improved = False
        while damping <= 1e16:
            root = math.sqrt(damping)
            padded = [
                [x / sizes[j] for x in column] + [root if k == j else 0.0 for k in range(p)]
                for j, column in enumerate(columns)
            ]
            basis = _orthonormalize(padded)
            if basis is not None:
                step = _times(basis[1], _times(basis[0], r + [0.0] * p))
                trial = [x + s / size for x, s, size in zip(b, step, sizes)]
                try:
                    r_new, columns_new, ss_new = evaluate(trial)
                except (BadStep, OverflowError):
                    ss_new = math.inf
                if ss_new < ss:
                    b, r, columns, ss = trial, r_new, columns_new, ss_new
                    damping = max(damping / 10.0, 1e-12)
                    improved = True
                    break
            damping *= 10.0
        if not improved:
            break

    # Close to the minimum the sum of squares no longer tells points apart, but the slope still does.
    offset, step = slope(r, columns)
    for _ in range(_CURVE_POLISH_STEPS):
        if step is None:
            break
        trial = [x + s for x, s in zip(b, step)]
        try:
            r_new, columns_new, ss_new = evaluate(trial)
        except (BadStep, OverflowError):
            break
        offset_new, step_new = slope(r_new, columns_new)
        if not offset_new < offset or ss_new > ss * (1.0 + 1e-6) + (1e-12 * size_y) ** 2:
            break
        b, r, columns, ss, offset, step = trial, r_new, columns_new, ss_new, offset_new, step_new

    basis = _orthonormalize(columns)
    if basis is None:
        raise ValueError("the points do not determine all the parameters; use fewer, or other starting values.")
    if offset > 1e-6 * math.sqrt(ss) + 1e-11 * size_y:
        raise ValueError("did not converge; use starting values closer to the answer.")
    q, inverse = basis
    return _finish(b, inverse, q, w, r, n - p)


# =====================================================================
# Tests
# =====================================================================


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest class

    statistic: float
    df: float
    p: float
    difference: float = 0.0
    std_err: float = 0.0
    df2: float = 0.0


def _t_result(difference: float, std_err: float, df: float) -> TestResult:
    t = difference / std_err
    return TestResult(t, df, t_two_sided(t, df), difference, std_err)


def _group(xs: Sequence[float], origin: float) -> tuple[int, float, float]:
    """Length, mean measured from ``origin``, and sample variance."""
    if len(xs) < 2:
        raise ValueError(f"needs at least 2 values in each list, got {len(xs)}.")
    return len(xs), mean(_shifted(xs, origin)), 0.0 if _is_constant(xs) else variance(xs, 1)


_NO_SCATTER = "the values have no scatter, so t is not defined."


def t_one_sample(xs: Sequence[float], mu: float) -> TestResult:
    n, m, var = _group(xs, mu)
    if var == 0.0:
        raise ValueError(_NO_SCATTER)
    return _t_result(m, math.sqrt(var / n), n - 1)


def t_two_samples(xs: Sequence[float], ys: Sequence[float], pooled: bool) -> TestResult:
    """Welch's test, or Student's with one variance for both lists if ``pooled``."""
    (n1, m1, v1), (n2, m2, v2) = _group(xs, xs[0]), _group(ys, xs[0])
    if v1 == 0.0 and v2 == 0.0:
        raise ValueError(_NO_SCATTER)
    if pooled:
        df = n1 + n2 - 2
        var = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        return _t_result(m1 - m2, math.sqrt(var * (1.0 / n1 + 1.0 / n2)), df)
    e1, e2 = v1 / n1, v2 / n2
    big = max(e1, e2)
    df = ((e1 + e2) / big) ** 2 / ((e1 / big) ** 2 / (n1 - 1) + (e2 / big) ** 2 / (n2 - 1))
    return _t_result(m1 - m2, math.sqrt(e1 + e2), df)


def t_paired(xs: Sequence[float], ys: Sequence[float]) -> TestResult:
    if len(xs) != len(ys):
        raise ValueError(f"needs two lists of the same length, got {len(xs)} and {len(ys)}.")
    differences = [x - y for x, y in zip(xs, ys)]
    size = max(abs(x) for x in (*xs, *ys))
    if max(differences) - min(differences) <= 8.0 * _EPS * size:
        raise ValueError("the differences have no scatter, so t is not defined.")
    return t_one_sample(differences, 0.0)


def chi2_goodness(observed: Sequence[float], expected: Sequence[float]) -> TestResult:
    if len(observed) != len(expected) or len(observed) < 2:
        raise ValueError(f"needs two lists of the same length, 2 or more, got {len(observed)} and {len(expected)}.")
    if any(o < 0.0 or o != math.floor(o) for o in observed):
        raise ValueError("observed values must be counts: whole numbers, not percentages or measurements.")
    if any(e <= 0.0 for e in expected):
        raise ValueError("expected counts must be positive.")
    total, total_expected = math.fsum(observed), math.fsum(expected)
    if abs(total - total_expected) > 1e-6 * total_expected:
        raise ValueError(
            f"observed adds up to {total:g} and expected to {total_expected:g}; give expected as counts with the same total."
        )
    chi2 = math.fsum((o - e) ** 2 / e for o, e in zip(observed, expected))
    df = len(observed) - 1
    return TestResult(chi2, df, chi2_upper(chi2, df))


def anova(groups: Sequence[Sequence[float]]) -> TestResult:
    """One-way analysis of variance."""
    origin = groups[0][0]
    stats = [_group(g, origin) for g in groups]
    n = sum(g[0] for g in stats)
    grand = math.fsum(size * m for size, m, _ in stats) / n
    between = math.fsum(size * (m - grand) ** 2 for size, m, _ in stats)
    within = math.fsum((size - 1) * var for size, _, var in stats)
    if within == 0.0:
        raise ValueError("the values of each list have no scatter, so F is not defined.")
    df1, df2 = len(stats) - 1, n - len(stats)
    f = (between / df1) / (within / df2)
    return TestResult(f, df1, f_upper(f, df1, df2), df2=df2)
