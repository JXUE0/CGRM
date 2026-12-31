"""Functions of lists of data for the engine: units, uncertainty and what each result assumes."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from cgrm import stats
from cgrm.dual import DualNumber
from cgrm.science import ZERO_DIMS, DimensionError, Dims, dims_scale, dims_sub, format_dims
from cgrm.special import chi2_upper

Sigmas = dict[str, float]


@dataclass(frozen=True)
class DataList:
    """Values that share one SI unit. Each point carries its own uncertainty."""

    items: list[DualNumber]
    dims: Dims

    @property
    def values(self) -> list[float]:
        return [x.val for x in self.items]


@dataclass(frozen=True)
class Record:
    """Named results of a fit or a test.

    ``sources`` holds the uncertainty that comes from the scatter of a fit, under keys such as ``[0]``. Several
    parameters share them, which is how their correlation is kept.
    """

    kind: str
    fields: list[tuple[str, float | DualNumber, Dims]]
    sources: Sigmas = field(default_factory=dict)


Note = Callable[[str], None]


def _has_err(x: DualNumber, sigmas: Sigmas) -> bool:
    return any(sigmas.get(k, 0.0) > 0.0 for k in x.sources)


# =====================================================================
# One number from one list
# =====================================================================


def _check_size(*lists: Sequence[float]) -> None:
    """Raise ValueError if the squares of the values do not fit in float64."""
    for values in lists:
        largest = max(map(abs, values), default=0.0)
        if largest > 1e150 or 0.0 < largest < 1e-150:
            raise ValueError("the values are too large or too small to square in float64; multiply them by a constant first.")


def summarize(name: str, x: DataList, note: Note) -> tuple[DualNumber, Dims]:
    n, values = len(x.items), x.values
    if name == "len":
        return DualNumber.const(n), ZERO_DIMS
    if name == "sum":
        return DualNumber.combine(math.fsum(values), [1.0] * n, x.items), x.dims
    if name == "mean":
        if any(p.uncertain for p in x.items):
            note("mean: err_rss comes from the err of the points, not from their scatter; sem(x) gives that")
        return DualNumber.combine(stats.mean(values), [1.0 / n] * n, x.items), x.dims
    if name in ("median", "min", "max"):
        order = sorted(range(n), key=lambda i: values[i])
        if name == "median":
            picked = [order[n // 2]] if n % 2 else [order[n // 2 - 1], order[n // 2]]
        else:
            picked = [order[0] if name == "min" else order[-1]]
        points = [x.items[i] for i in picked]
        share = 1.0 / len(points)
        slopes = [share if i in picked else 0.0 for i in range(n)]
        return DualNumber.of_list(name, math.fsum(share * p.val for p in points), slopes, x.items), x.dims

    population = name in ("pstdev", "pvariance")
    ddof = 0 if population else 1
    _check_size(values)
    var = stats.variance(values, ddof)
    note(f"{name}: {'population (n)' if population else 'sample (n - 1)'}")
    m = stats.mean(values)
    slopes = [2.0 * (v - m) / (n - ddof) for v in values]
    spread = DualNumber.of_list("variance", var, slopes, x.items, float(n - ddof))
    if name in ("variance", "pvariance"):
        return spread, dims_scale(x.dims, 2.0)
    sd = spread.sqrt()
    share = 1.0 / math.sqrt(n)
    return sd.scale(share, share * sd.val, name) if name == "sem" else sd, x.dims


# =====================================================================
# Fits
# =====================================================================


def _weights(name: str, y: DataList, sigmas: Sigmas, note: Note) -> list[float] | None:
    """1 / err of each y, or None if the points have no err of their own.

    An err that many points share, such as that of a calibration constant, moves them together. It says nothing
    about which point to trust more, so it does not count here; it reaches the results through the derivatives.
    """
    total: dict[str, float] = {}
    users: dict[str, int] = {}
    for p in y.items:
        for k in p.sources:
            users[k] = users.get(k, 0) + 1
            total[k] = total.get(k, 0.0) + (p.partials.get(k, 0.0) * sigmas.get(k, 0.0)) ** 2
    # What only one point uses is its own. If some point has nothing of its own, as in y - mean(y), what mostly
    # moves one point counts as its own too.
    each_has_own = all(any(users[k] == 1 and sigmas.get(k, 0.0) > 0.0 for k in p.sources) for p in y.items)
    own: list[float] = []
    for i, p in enumerate(y.items):
        mine = {
            k: sigmas.get(k, 0.0)
            for k in p.sources
            if users[k] == 1
            or not each_has_own
            and (p.partials.get(k, 0.0) * sigmas.get(k, 0.0)) ** 2 > 0.5 * total[k]
        }
        err = math.sqrt(math.fsum((g * mine[k]) ** 2 for k, g in p.partials.items() if k in mine))
        try:
            found = p.spread(mine, len(y.items))
        except OverflowError:
            note(f"{name}: a value of y is too long to check its err, which is first-order")
            found = None
        except ValueError as exc:
            raise ValueError(f"value {i} of y has no useful err: {exc}; leave it out, or give y its own err.") from exc
        if found is not None:
            err = found.err
            note(f"{name}: the formula of y bends within the err, so the err in each weight comes from recalculating y")
            if found.heavy:
                note(f"{name}: WARNING, some values of y can be extreme within their err, so their weights are only a guess")
        own.append(err)
    if not any(own):
        return None
    if not all(own):
        if all(_has_err(p, sigmas) for p in y.items):
            raise ValueError("the y values share their err unevenly; fit them without it and apply it to the result.")
        raise ValueError("some y values have err and some do not; give err for all of them or for none.")
    return [1.0 / e for e in own]


def _three_digits(x: float) -> str:
    return f"{x:.3g}" if x < 999.5 else f"{x:.0f}"


def _fit_record(
    name: str,
    fit: stats.Fit,
    labels: Sequence[str],
    dims: Sequence[Dims],
    y: DataList,
    weights: list[float] | None,
    extra: list[tuple[str, float | DualNumber, Dims]],
    note: Note,
) -> Record:
    fields: list[tuple[str, float | DualNumber, Dims]] = []
    sources: Sigmas = {}
    if weights is None:
        scatter = math.sqrt(fit.residual_ss / fit.df)
        if scatter > 0.0:
            sources = {f"[{k}]": scatter for k in range(len(labels))}
        for label, value, spread, gain, d in zip(labels, fit.params, fit.spread, fit.gain, dims):
            own = {f"[{k}]": g for k, g in enumerate(spread) if g != 0.0 and scatter > 0.0}
            total = DualNumber.combine(value, [*gain, 1.0], [*y.items, DualNumber(0.0, own)])
            fields.append((label, total if total.uncertain else value, d))
        plus = ", plus the err that the points share" if any(p.uncertain for p in y.items) else ""
        note(f"{name}: every point weighs the same; err_rss is the standard error from the scatter (df = {fit.df}){plus}")
        fields += extra
        fields.append(("residual_stdev", scatter, y.dims))
    else:
        for label, value, gain, d in zip(labels, fit.params, fit.gain, dims):
            fields.append((label, DualNumber.combine(value, gain, y.items), d))
        note(f"{name}: points weigh 1/err**2; err_rss comes only from the err of y")
        fields += extra
        sources_seen = [k for p in y.items for k in p.sources]
        if len(sources_seen) != len(set(sources_seen)):
            note(f"{name}: the points share part of their err, so chi2_red is not given")
        elif fit.df > 0:
            reduced = fit.residual_ss / fit.df
            fields.append(("chi2_red", reduced, ZERO_DIMS))
            if chi2_upper(fit.residual_ss, fit.df) < 0.01:
                note(
                    f"{name}: WARNING, the points are further from the fit than their err explains "
                    f"(chi2_red = {_three_digits(reduced)}); err is too small or the model is wrong"
                )
    fields.append(("df", float(fit.df), ZERO_DIMS))
    return Record("fit", fields, sources)


START_UNIT_HINT = "A starting value can carry a unit: declare k0 with assert, with its unit, and write k=k0."
_X_ERR = "Declare x without err and include its effect in the err of y: sqrt(err_y**2 + (slope*err_x)**2)."


def fit_polynomial(name: str, x: DataList, y: DataList, degree: int, sigmas: Sigmas, note: Note) -> Record:
    if len(x.items) != len(y.items):
        raise ValueError(f"needs two lists of the same length, got {len(x.items)} and {len(y.items)}.")
    if any(_has_err(p, sigmas) for p in x.items):
        raise ValueError(f"the x values have err, and a fit takes x as exact. {_X_ERR}")
    _check_size(x.values, y.values)
    weights = _weights(name, y, sigmas, note)
    fit = stats.fit_polynomial(x.values, y.values, weights, degree)
    dims = [dims_sub(y.dims, dims_scale(x.dims, float(k))) for k in range(degree + 1)]
    extra: list[tuple[str, float | DualNumber, Dims]] = []
    r2 = stats.r_squared(y.values, weights, fit.residual_ss)
    if name == "fit_line":
        fit = stats.Fit(fit.params[::-1], fit.spread[::-1], fit.gain[::-1], fit.residual_ss, fit.df)
        dims.reverse()
        labels = ["slope", "intercept"]
        if r2 is not None:
            extra.append(("r", math.copysign(math.sqrt(r2), fit.params[0]), ZERO_DIMS))
    else:
        labels = [f"c{k}" for k in range(degree + 1)]
    if r2 is not None:
        extra.append(("r2", r2, ZERO_DIMS))
    return _fit_record(name, fit, labels, dims, y, weights, extra, note)


def fit_curve(
    y: DataList,
    model: Callable[[list[DualNumber]], DataList],
    start: Sequence[tuple[str, float, Dims]],
    sigmas: Sigmas,
    note: Note,
) -> Record:
    labels = [label for label, _, _ in start]
    reserved = {"df", "chi2_red", "residual_stdev"}.intersection(labels)
    if reserved:
        raise ValueError(f"'{min(reserved)}' is the name of a result of the fit; give the parameter another name.")
    keys = [f"__fit_{label}" for label in labels]

    def evaluate(params: list[float]) -> tuple[list[float], list[list[float]]]:
        out = model([DualNumber.variable(k, p) for k, p in zip(keys, params)])
        if out.dims != y.dims:
            raise DimensionError(
                f"the model gives [{format_dims(out.dims)}] and y is [{format_dims(y.dims)}]."
            )
        if len(out.items) not in (1, len(y.items)):
            raise ValueError(f"the model gives {len(out.items)} values and y has {len(y.items)}.")
        items = out.items * (len(y.items) // len(out.items))
        if any(sigmas.get(k, 0.0) for p in out.items for k in p.sources if k not in keys):
            raise ValueError(f"the model uses values with err, and a fit takes them as exact. {_X_ERR}")
        return [p.val for p in items], [[p.partials.get(k, 0.0) for p in items] for k in keys]

    _check_size(y.values)
    weights = _weights("fit_curve", y, sigmas, note)
    fit = stats.fit_curve(evaluate, [v for _, v, _ in start], y.values, weights)
    record = _fit_record("fit_curve", fit, labels, [d for _, _, d in start], y, weights, [], note)
    note("fit_curve: best fit near the starting values; others may exist")
    return record


# =====================================================================
# Tests
# =====================================================================


def _test_record(result: stats.TestResult, dims: Dims) -> Record:
    return Record(
        "test",
        [
            ("t", result.statistic, ZERO_DIMS),
            ("df", float(result.df), ZERO_DIMS),
            ("p", result.p, ZERO_DIMS),
            ("mean_diff", DualNumber(result.difference, {"[0]": 1.0}), dims),
        ],
        {"[0]": result.std_err},
    )


def hypothesis_test(name: str, args: Sequence[DataList | tuple[DualNumber, Dims]], sigmas: Sigmas, note: Note) -> Record:
    """Each argument is a list, or a number with its unit for the mean of a one-sample t test."""
    lists = [a for a in args if isinstance(a, DataList)]
    single = args[1] if name == "t_test" and not isinstance(args[1], DataList) else None
    if len(lists) + (single is not None) != len(args) or not isinstance(args[0], DataList):
        raise ValueError("needs lists of data, such as t_test(a, b).")
    first = lists[0]
    # Zero is zero in any unit, except for an absolute temperature.
    zero_mean = single is not None and single[0].val == 0.0 and single[1] == ZERO_DIMS
    all_dims = [x.dims for x in lists] + ([single[1]] if single is not None and not zero_mean else [])
    for d in all_dims:
        if d != first.dims:
            raise DimensionError(f"{name}: values must have the same unit, got [{format_dims(first.dims)}] and [{format_dims(d)}].")
    if any(_has_err(p, sigmas) for x in lists for p in x.items) or (single is not None and _has_err(single[0], sigmas)):
        note(f"{name}: uses the scatter of the values, not their err")
    _check_size(*(x.values for x in lists))

    if name == "chi2_test":
        if first.dims != ZERO_DIMS:
            raise DimensionError("chi2_test needs counts, without unit.")
        result = stats.chi2_goodness(lists[0].values, lists[1].values)
        note("chi2_test: goodness of fit, df = categories - 1")
        if min(lists[1].values) < 5.0:
            note("chi2_test: WARNING, an expected count is below 5, so p is only approximate")
        fields = [("chi2", result.statistic, ZERO_DIMS), ("df", float(result.df), ZERO_DIMS), ("p", result.p, ZERO_DIMS)]
        return Record("test", fields)
    if name == "anova":
        result = stats.anova([x.values for x in lists])
        note("anova: one-way, assumes normal data with equal variances; a small p says that some mean differs, not which")
        return Record(
            "test",
            [
                ("F", result.statistic, ZERO_DIMS),
                ("df1", float(result.df), ZERO_DIMS),
                ("df2", float(result.df2), ZERO_DIMS),
                ("p", result.p, ZERO_DIMS),
            ],
        )
    if single is not None:
        note("t_test: two-sided, one sample against a mean; assumes normal data")
        return _test_record(stats.t_one_sample(first.values, single[0].val), first.dims)
    a, b = lists[0].values, lists[1].values
    if name == "t_test_paired":
        note("t_test_paired: two-sided, on the difference of each pair; assumes normal differences")
        return _test_record(stats.t_paired(a, b), first.dims)
    pooled = name == "t_test_pooled"
    how = "equal variances (Student)" if pooled else "unequal variances (Welch)"
    note(f"{name}: two-sided, independent samples with {how}; assumes normal data")
    return _test_record(stats.t_two_samples(a, b, pooled), first.dims)
