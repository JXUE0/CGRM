"""Calculations with units, uncertainty and data. The right answers come from maths.py."""
from __future__ import annotations

import json
import math

import maths as m


def cmd(*parts: dict) -> str:
    return json.dumps(list(parts))


def let(s: str, o, unit: str = "", err=None) -> dict:
    out = {"op": "assert", "s": s, "r": "v", "o": o}
    if unit:
        out["unit"] = unit
    if err is not None:
        out["err"] = err
    return out


def ev(code: str, **k) -> dict:
    return {"op": "eval", "code": code, **k}


def shown(x: list[float]) -> str:
    return ", ".join(str(v) for v in x)


def questions() -> list[dict]:
    out = []

    def add(name, text, truth, request, field, **k):
        out.append({"id": f"cgrm-{name}", "pack": "cgrm", "kind": "number", "text": text, "truth": truth,
                    "check": {"request": request, "at": field}, **k})

    v = [0.52, 1.07, 1.61, 2.18, 2.74, 3.35, 3.91, 4.46]
    i = [1.31, 2.42, 3.71, 4.86, 6.27, 7.41, 8.93, 9.94]
    e = [0.05, 0.05, 0.08, 0.08, 0.12, 0.12, 0.2, 0.2]
    add("weighted-line",
        f"I measured the current through a resistor. Voltage in V: {shown(v)}. Current in mA: {shown(i)}. Standard "
        f"uncertainty of each current in mA: {shown(e)}. Fit a straight line of current against voltage, weighting each "
        "reading by 1/uncertainty^2 and taking the uncertainties as they are, without rescaling them to the scatter. "
        "What is the standard uncertainty of the slope, in mA/V?",
        m.line(v, i, e)["slope_err"],
        cmd(let("V", v), let("I", i, err=e), ev("f = fit_line(V, I); f_slope")), "err_rss")

    t = [0.0, 1.5, 3.0, 4.5, 6.0, 8.0, 10.0, 13.0, 16.0]
    c = [8.12, 6.27, 4.71, 3.79, 2.77, 1.98, 1.49, 0.71, 0.52]
    k = m.curve(lambda x, a, b: a * math.exp(-b * x), t, c, [8.0, 0.2])[1]
    add("decay-fit",
        f"A drug's concentration in blood falls as C = A*exp(-k*t). Times in hours: {shown(t)}. Concentrations in mg/L: "
        f"{shown(c)}. Find k by least squares on C itself, not on its logarithm, with equal weights. Give k in 1/h.",
        k, cmd(let("t", t), let("C", c), ev("f = fit_curve(C, A*exp(-k*t), A=8, k=0.2); f_k")), "value")

    a = [14.21, 13.87, 14.55, 14.02, 14.38, 13.69, 14.47, 14.11]
    b = [14.63, 15.42, 13.98, 15.87, 14.29, 15.11]
    va, vb = m.variance(a) / len(a), m.variance(b) / len(b)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    add("welch",
        f"Two alloys were tested for hardness. Alloy A: {shown(a)}. Alloy B: {shown(b)}. What is the two-sided p-value of "
        "Welch's t-test (unequal variances) for a difference in mean hardness?",
        m.t_tail((m.mean(a) - m.mean(b)) / math.sqrt(va + vb), dof),
        cmd(let("a", a), let("b", b), ev("t_test(a, b)")), "p")

    g = [[21.4, 22.9, 20.8, 23.1, 22.2], [23.7, 24.9, 22.6, 24.1], [21.9, 23.3, 22.8, 24.6, 23.9, 22.1]]
    every = [x for group in g for x in group]
    between = math.fsum(len(x) * (m.mean(x) - m.mean(every)) ** 2 for x in g) / (len(g) - 1)
    within = math.fsum((x - m.mean(group)) ** 2 for group in g for x in group) / (len(every) - len(g))
    add("anova",
        "Plants grew under three lamps. Heights in cm, lamp 1: " + shown(g[0]) + ". Lamp 2: " + shown(g[1]) + ". Lamp 3: "
        + shown(g[2]) + ". What is the p-value of the one-way analysis of variance?",
        m.f_tail(between / within, len(g) - 1, len(every) - len(g)),
        cmd(*[let(n, x) for n, x in zip("abc", g)], ev("anova(a, b, c)")), "p")

    r, temp, p, aa, bb = 8.31446261815324, 310.0, 62e5, 0.3640, 4.267e-5
    vm = m.bisect(lambda x: (p + aa / x**2) * (x - bb) - r * temp, 2.0e-4, 1.0e-3)
    add("van-der-waals",
        "Carbon dioxide at 310 K and 62 bar follows the van der Waals equation (P + a/V^2)(V - b) = R*T, with a = 0.3640 "
        "Pa m^6/mol^2 and b = 4.267e-5 m^3/mol. What is its molar volume in cm^3/mol? Take the solution of the gas, the "
        "largest one.", vm * 1e6,
        cmd(ev("solve((62e5 + 0.3640/V**2)*(V - 4.267e-5) - 8.31446261815324*310, V, 0.0004)*1e6")), "value")

    c2 = 0.01438776877
    x1, x2 = c2 / (14e-6 * 288.15), c2 / (8e-6 * 288.15)
    add("planck",
        "What fraction of all the power that a black body at 288.15 K radiates has wavelengths between 8 and 14 "
        "micrometres? Give it as a number between 0 and 1.",
        m.simpson(lambda x: x**3 / math.expm1(x), x1, x2) / (math.pi**4 / 15),
        cmd(ev("integrate(x**3/(exp(x)-1), x, 0.01438776877/(14e-6*288.15), 0.01438776877/(8e-6*288.15))*15/pi**4")), "value")

    pairs = [(3.175e-3, 0.008e-3), (7840.0, 25.0), (1261.0, 3.0), (0.300, 0.001), (3.46, 0.05)]
    eta = lambda d, ps, pf, h, time: 2 * (d / 2) ** 2 * 9.80665 * (ps - pf) / (9 * h / time)
    add("viscosity",
        "A steel ball falls at constant speed through glycerine. Its diameter is 3.175 +/- 0.008 mm and its density 7840 "
        "+/- 25 kg/m^3. The liquid's density is 1261 +/- 3 kg/m^3. It falls 30.0 +/- 0.1 cm in 3.46 +/- 0.05 s. By Stokes' "
        "law, eta = 2*r^2*g*(rho_ball - rho_liquid)/(9*v), with r the radius and g = 9.80665 m/s^2 exactly. The +/- are "
        "independent standard uncertainties. What is the combined standard uncertainty of eta, in Pa s?",
        m.rss(eta, pairs),
        cmd(let("d", 3.175, "mm", 0.008), let("pb", 7840, "kg/m^3", 25), let("pl", 1261, "kg/m^3", 3),
            let("h", 30.0, "cm", 0.1), let("t", 3.46, "s", 0.05), ev("2*(d/2)**2*g_0*(pb-pl)/(9*h/t)")), "err_rss")

    s = 0x6A09E667
    rot = lambda x, n: ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF
    for _ in range(24):
        s = ((rot(s, 7) ^ rot(s, 18)) + 0x9E3779B9) & 0xFFFFFFFF
    out.append({"id": "cgrm-mixer", "pack": "cgrm", "kind": "hex", "truth": f"{s:08x}",
                "text": "Start with the unsigned 32-bit number s = 0x6a09e667. Repeat this step 24 times: s = (rotr(s, 7) "
                        "XOR rotr(s, 18)) + 0x9e3779b9, modulo 2^32, where rotr(s, n) turns s right by n bits. What is s "
                        "at the end? Give 8 hexadecimal digits.",
                "check": {"request": cmd(ev("s = 0x6a09e667"), ev("s = add_mod32(rotr32(s,7) ^ rotr32(s,18), 0x9e3779b9)", repeat=24)),
                          "at": "value"}})

    t = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    d = [2.31, 5.02, 9.44, 14.83, 21.79, 29.46, 39.12, 49.35]
    add("cart",
        f"A cart rolls down a slope. Times in s: {shown(t)}. Distances from a mark in cm: {shown(d)}. Fit the parabola d = "
        "c0 + c1*t + c2*t^2 by ordinary least squares. What is the cart's acceleration, in m/s^2?",
        2 * m.poly(t, d, 2)[2] / 100,
        cmd(let("t", t, "s"), let("d", d, "cm"), ev("f = fit_poly(t, d, 2); 2*f_c2")), "value")

    # Conventional atomic weights of the CIAAW.
    w = {"K": 39.0983, "Al": 26.9815384, "S": 32.06, "O": 15.999, "H": 1.008}
    alum = w["K"] + w["Al"] + 2 * (w["S"] + 4 * w["O"]) + 12 * (2 * w["H"] + w["O"])
    add("alum",
        "I need 750 mL of a solution with 0.0385 mol/L of aluminium ions, from potassium alum, KAl(SO4)2 with 12 molecules "
        "of water of crystallization. My alum is 98.2 % pure by mass. How many grams of it do I weigh?",
        alum * 0.0385 * 0.75 / 0.982,
        cmd(let("c", 0.0385, "mol/L"), let("V", 750, "mL"), ev("molar_mass(\"KAl(SO4)2(H2O)12\")*c*V/0.982*1000")), "value")

    kt = 1.380649e-23 * 300
    mass = 28.014e-3 / 6.02214076e23
    speed = lambda u: 4 * math.pi * (mass / (2 * math.pi * kt)) ** 1.5 * u * u * math.exp(-mass * u * u / (2 * kt))
    add("fast-molecules",
        "What fraction of the molecules of nitrogen gas, N2 with a molar mass of 28.014 g/mol, move faster than 1000 m/s at "
        "300 K, by the Maxwell-Boltzmann distribution of speeds?",
        m.simpson(speed, 1000, 6000),
        cmd(ev("a = 28.014e-3/(8.31446261815324*300); 4*pi*(a/(2*pi))**1.5*integrate(u**2*exp(-a*u**2/2), u, 1000, 6000)")), "value")

    seen = [187, 48, 78, 14]
    want = [sum(seen) * x / 16 for x in (9, 3, 3, 1)]
    add("peas",
        "A cross of peas should give four kinds of plant in the proportion 9 : 3 : 3 : 1. I counted 187, 48, 78 and 14. What "
        "is the p-value of the chi-square test of those proportions?",
        m.chi2_tail(math.fsum((o - x) ** 2 / x for o, x in zip(seen, want)), 3),
        cmd(let("o", seen), let("x", want), ev("chi2_test(o, x)")), "p")

    out.append({"id": "cgrm-control", "pack": "cgrm", "control": True, "kind": "number", "truth": 750.0,
                "text": "A recipe for 4 people uses 300 g of flour. How many grams do 10 people need?"})
    return out
