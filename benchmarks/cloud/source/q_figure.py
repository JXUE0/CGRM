"""Plots of data and curves, each with a number to read from it. The right lines and numbers come from maths.py."""
from __future__ import annotations

import json
import math

import maths as m
from q_cgrm import ev, let, shown


def dense(f, a: float, b: float, n: int = 160) -> list[tuple[float, float]]:
    return [(a + (b - a) * k / n, f(a + (b - a) * k / n)) for k in range(n + 1)]


def questions() -> list[dict]:
    out = []

    def add(name, text, truth, commands, code, value, curve, data=None, bars=None, **k):
        request = json.dumps([*commands, {"op": "figure", "code": code}])
        out.append({"id": f"figure-{name}", "pack": "figure", "kind": "figure", "text": text, "truth": truth, "data": data, "curve": curve, "bars": bars,
                    "check": {"request": request, "at": value, "factor": k.pop("factor", 1)}, **k})

    how = " Draw each reading as a circle, on linear axes, and the fitted line as one line from the first reading to the last."

    F = [0.4, 0.9, 1.5, 2.1, 2.8, 3.4, 4.1]
    d = [6.3, 13.1, 22.9, 31.2, 42.8, 50.6, 62.4]
    e = [0.6, 0.6, 0.9, 0.9, 1.4, 1.4, 2.0]
    f = m.line(F, d, e)
    add("spring", f"A spring was loaded with these forces in N: {shown(F)}. It stretched, in mm: {shown(d)}, with these standard uncertainties in mm: {shown(e)}. "
        "Plot the stretch against the force, with a vertical error bar of plus and minus one uncertainty on each reading, and the straight line that fits them weighting each "
        "reading by 1/uncertainty^2." + how + " What is the slope of the line, in mm/N?", f["slope"],
        [let("F", F, "N"), let("d", d, "mm", e), ev("f = fit_line(F, d)")], 'title("Spring"); plot(F, d, f); show(f_slope in mm/N)', "f_slope",
        dense(lambda x: f["intercept"] + f["slope"] * x, F[0], F[-1]), list(zip(F, d)), e, factor=1000)

    T = [288.0, 296.0, 303.0, 311.0, 318.0, 325.0]
    k = [0.0121, 0.0247, 0.0433, 0.0862, 0.146, 0.251]
    x, y = [1 / t for t in T], [math.log(v) for v in k]
    f = m.line(x, y)
    add("arrhenius", f"The rate constant of a reaction was measured at these temperatures in K: {shown(T)}. The constants, in 1/s, were {shown(k)}. Plot the natural "
        "logarithm of the constant against 1/T, with the straight line of ordinary least squares." + how + " What is the activation energy, in kJ/mol? Use "
        "R = 8.314463 J/(mol K).", -f["slope"] * 8.31446261815324 / 1000, [let("T", T, "K"), let("k", k), ev("x = 1/T; y = log(k); f = fit_line(x, y); Ea = -f_slope*R_gas")],
        'title("Arrhenius plot"); plot(x, y, f); show(Ea in kJ/mol)', "Ea", dense(lambda v: f["intercept"] + f["slope"] * v, x[-1], x[0]), sorted(zip(x, y)), factor=1e-3)

    S = [0.15, 0.3, 0.6, 1.2, 2.4, 4.8, 9.6]
    v = [11.9, 21.8, 35.1, 53.6, 70.2, 85.9, 92.7]
    mm = lambda s, vmax, km: vmax * s / (km + s)
    vmax, km = m.curve(mm, S, v, [100.0, 1.0])
    add("enzyme", f"An enzyme was tested with these concentrations of substrate in mmol/L: {shown(S)}. Its speeds, in nmol/min, were {shown(v)}. Plot the speed against the "
        "concentration with the curve v = Vmax*S/(Km + S) that fits them by least squares on v, with equal weights." + how + " What is Km, in mmol/L?", km,
        [let("S", S), let("v", v), ev("f = fit_curve(v, Vmax*S/(Km+S), Vmax=100, Km=1)")], 'title("Enzyme"); plot(S, v, f); show(f_Km)', "f_Km",
        dense(lambda s: mm(s, vmax, km), S[0], S[-1]), list(zip(S, v)))

    L = [0.31, 0.44, 0.58, 0.73, 0.86, 1.02, 1.17]
    P = [1.109, 1.337, 1.522, 1.719, 1.853, 2.031, 2.164]
    y = [p * p for p in P]
    f = m.line(L, y)
    add("pendulum", f"I timed a pendulum with these lengths in m: {shown(L)}. One full swing took, in s: {shown(P)}. Plot the square of the period against the length, with the "
        "straight line of ordinary least squares, free to miss the origin." + how + " What value of g does the slope give, in m/s^2?", 4 * math.pi**2 / f["slope"],
        [let("L", L, "m"), let("P", P, "s"), ev("f = fit_line(L, P**2); g = 4*pi**2/f_slope")], 'title("Pendulum"); plot(L, P**2, f); show(g)', "g",
        dense(lambda v: f["intercept"] + f["slope"] * v, L[0], L[-1]), list(zip(L, y)))

    t = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
    h = [1.71, 2.09, 2.38, 2.56, 2.66, 2.63, 2.54, 2.31]
    c = m.poly(t, h, 2)
    add("throw", f"A ball was filmed after it was thrown upwards. Times in s: {shown(t)}. Heights in m: {shown(h)}. Plot the height against the time with the parabola that fits it by "
        "ordinary least squares." + how + " At what height is the top of the fitted parabola, in m?", c[0] - c[1] ** 2 / (4 * c[2]),
        [let("t", t, "s"), let("h", h, "m"), ev("f = fit_poly(t, h, 2); top = f_c0 - f_c1**2/(4*f_c2)")], 'title("Throw"); plot(t, h, f); show(top)', "top",
        dense(lambda v: c[0] + c[1] * v + c[2] * v * v, t[0], t[-1]), list(zip(t, h)))

    t = [0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0]
    N = [962.0, 741.0, 588.0, 449.0, 318.0, 203.0, 131.0, 67.0]
    a, k1 = m.curve(lambda u, p, q: p * math.exp(-q * u), t, N, [950.0, 0.02])
    add("half-life", f"A counter measured a radioactive sample. Times in min: {shown(t)}. Counts: {shown(N)}. Plot the counts against the time with the curve N = A*exp(-k*t) that fits "
        "them by least squares on N, with equal weights." + how + " What is the half-life, in min?", math.log(2) / k1,
        [let("t", t), let("N", N), ev("f = fit_curve(N, A*exp(-k*t), A=950, k=0.02); half = log(2)/f_k")], 'title("Decay"); plot(t, N, f); show(half)', "half",
        dense(lambda u: a * math.exp(-k1 * u), t[0], t[-1]), list(zip(t, N)))

    c = [2.0, 4.0, 6.5, 9.0, 12.0, 15.0]
    A = [0.093, 0.171, 0.268, 0.379, 0.488, 0.621]
    f = m.line(c, A)
    add("beer", f"Standards of a dye with these concentrations in mg/L, {shown(c)}, had these absorbances: {shown(A)}. Plot the absorbance against the concentration with the straight line of "
        "ordinary least squares, free to miss the origin." + how + " An unknown sample has an absorbance of 0.412. What is its concentration by that line, in mg/L?",
        (0.412 - f["intercept"]) / f["slope"], [let("c", c), let("A", A), ev("f = fit_line(c, A); unknown = (0.412 - f_intercept)/f_slope")],
        'title("Calibration"); plot(c, A, f); show(unknown)', "unknown", dense(lambda v: f["intercept"] + f["slope"] * v, c[0], c[-1]), list(zip(c, A)))

    r = [0.387, 0.723, 1.0, 1.524, 5.203, 9.537]
    y0 = [0.241, 0.615, 1.0, 1.881, 11.862, 29.457]
    x, y = [math.log10(v) for v in r], [math.log10(v) for v in y0]
    f = m.line(x, y)
    add("kepler", f"Six planets are at these mean distances from the Sun, in astronomical units: {shown(r)}. Their years last, in Earth years: {shown(y0)}. Plot the base-10 logarithm of the year "
        "against the base-10 logarithm of the distance, on linear axes of those logarithms, with the straight line of ordinary least squares." + how
        + " What is the slope of the line? Give at least 5 significant digits.", f["slope"], [let("r", r), let("T", y0), ev("x = log10(r); y = log10(T); f = fit_line(x, y)")],
        'title("Planets"); plot(x, y, f); show(f_slope)', "f_slope", dense(lambda v: f["intercept"] + f["slope"] * v, x[0], x[-1]), list(zip(x, y)), tol=3e-4)

    how = " Draw the curve as one line, on linear axes."
    gain = lambda w: w / math.sqrt(w * w + 1450.0**2)
    add("filter", "A high-pass filter with a cut-off of 1450 Hz lets through the fraction G = f/sqrt(f^2 + 1450^2) of a tone of frequency f in Hz. Plot G against f from 0 to 6000 Hz." + how
        + " At what frequency does G reach 0.9, in Hz?", 1450 * 0.9 / math.sqrt(1 - 0.81), [ev("w = solve(w/sqrt(w**2+1450**2) - 0.9, w, 3000)")],
        'title("High pass"); curve(q/sqrt(q**2+1450**2), q, 0, 6000, G); show(w)', "w", dense(gain, 0, 6000))

    swing = lambda u: 3 * math.exp(-0.4 * u) * math.cos(2.1 * u)
    low = m.bisect(lambda u: -0.4 * math.cos(2.1 * u) - 2.1 * math.sin(2.1 * u), 1.0, 2.0)
    add("damped", "A weight on a spring moves as x(t) = 3*exp(-0.4*t)*cos(2.1*t), with x in cm and t in s. Plot x against t from 0 to 9 s." + how
        + " What is the lowest value that x reaches, in cm?", swing(low), [ev("m = solve(-0.4*cos(2.1*u) - 2.1*sin(2.1*u), u, 1.4); low = 3*exp(-0.4*m)*cos(2.1*m)")],
        'title("Damped swing"); curve(3*exp(-0.4*t)*cos(2.1*t), t, 0, 9, x); show(low)', "low", dense(swing, 0, 9, 400))

    glow = lambda u: u**3 / math.expm1(u) if u else 0.0
    peak = m.bisect(lambda u: 3 * (1 - math.exp(-u)) - u, 2.0, 4.0)
    add("glow", "Plot y = x^3/(exp(x) - 1) for x from 0.01 to 12." + how + " What is the value of y at its highest point?", glow(peak),
        [ev("p = solve(3*(1-exp(-u)) - u, u, 3); top = p**3/(exp(p)-1)")], 'title("Glow"); curve(x**3/(exp(x)-1), x, 0.01, 12, y); show(top)', "top", dense(glow, 0.01, 12, 400))

    lj = lambda d: 4 * 0.997 * ((3.4 / d) ** 12 - (3.4 / d) ** 6)
    add("argon", "Two argon atoms at a distance r in angstroms have the energy U = 4*0.997*((3.4/r)^12 - (3.4/r)^6), in kJ/mol. Plot U against r from 3.3 to 8 angstroms." + how
        + " What is U at the distance where the atoms attract each other with the greatest force, in kJ/mol?", lj(3.4 * (26 / 7) ** (1 / 6)),
        [ev("r = 3.4*(26/7)**(1/6); U = 4*0.997*((3.4/r)**12 - (3.4/r)**6)")], 'title("Argon"); curve(4*0.997*((3.4/d)**12-(3.4/d)**6), d, 3.3, 8, U_r); show(U)', "U", dense(lj, 3.3, 8, 400))

    out.append({"id": "figure-control", "pack": "figure", "control": True, "kind": "number", "truth": 23.0,
                "text": "A straight line on a graph goes through the points (0, 3) and (4, 11). What is y at x = 10? No drawing is needed."})
    return out
