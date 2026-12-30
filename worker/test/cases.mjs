/** Commands run by both the CGRM program and the website's engine. Each entry starts with empty memory. */
const value = (s, o, extra = {}) => ({ op: "assert", s, r: "value", o, ...extra });
const calc = (code, extra = {}) => ({ op: "eval", code, ...extra });

export const cases = {
  "names are case-sensitive": [value("M", 10), value("m", 2), calc("M / m"), calc("M - m")],
  "wrong case is an error": [value("M", 10), calc("m + 1")],
  "i is a variable without repeat": [value("i", 5), calc("i * 2")],
  "i counts with repeat": [value("s", 0), calc("s = s + i", { repeat: 10 })],
  "a - L is exact after a = L": [value("L", 1.45, { err: 0.004 }), calc("a = L; a - L")],
  "tiny values differ": [calc("1e-12 == 2e-12"), calc("1e-12 == 1e-12")],
  "metres and seconds": [value("a", 5, { unit: "m" }), value("b", 3, { unit: "s" }), calc("a + b")],
  "units convert": [value("a", 5, { unit: "m" }), value("b", 30, { unit: "cm" }), calc("a + b"), calc("a / b")],
  "pendulum": [value("L", 145, { err: 0.4, unit: "cm" }), value("g", 9.80665, { err: 0.005, unit: "m/s^2" }), calc("2 * pi * sqrt(L / g)")],
  "radioactive decay": [value("N0", 2500, { err: 15 }), value("lam", 0.087, { err: 0.0025 }), value("t", 14.3, { err: 0.08 }), calc("N0 * exp(-(lam * t))")],
  "cancellation": [calc("((9999991 * 9999989) - (9999990 ** 2)) + (sqrt(137) / log(7.5))")],
  "sha-256 sigma1": [value("e", 0x510e527f), calc("rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)")],
  "bitwise": [calc("~0"), calc("add_mod32(4294967295, 2)"), calc("5 & 3 | 8"), calc("-1 & 1")],
  "counts and times in words": [
    { op: "assert", s: "n", r: "value", o: 1200, err: 35, unit: "counts" }, { op: "assert", s: "t", r: "value", o: 2, unit: "minutes" },
    { op: "assert", s: "T", r: "value", o: 8.02, unit: "days" }, { op: "assert", s: "h", r: "value", o: 1, unit: "d" },
    { op: "assert", s: "c", r: "value", o: 3, unit: "molecules/L" }, { op: "assert", s: "k", r: "value", o: 1, unit: "kcount" },
    calc("n / t"), calc("h / T"), calc("c * t"),
  ],
  "constants": [calc("h_planck * c_0"), calc("G_grav * m_e"), calc("c_0 = 1"), calc("R_gas / N_A == k_B")],
  "temperature": [value("t", 25, { unit: "degC" }), value("d", 10, { unit: "delta_degC" }), calc("t + d"), value("bad", -300, { unit: "degC" })],
  "molar mass": [calc("molar_mass(H2O)"), calc('molar_mass("Ca(OH)2")'), calc("molar_mass(Xx)")],
  "solve": [calc("solve(x**3 - 2, x, 1)"), value("k", 2, { err: 0.1 }), calc("solve(x**2 - k, x, 1)"), calc("solve(x**2 + 1, x, 0.5)")],
  "integrate": [calc("integrate(exp(-x**2), x, -5, 5)"), calc("integrate(sin(x), x, 0, pi)"), calc("integrate(1/x**2, x, -1, 1)")],
  "functions": ["sqrt(2)", "sin(1)", "cos(1)", "tan(1)", "exp(1)", "log(10)", "log10(2)", "abs(-3)", "inv(8)", "2 ** 0.5", "neg(3)"].map((c) => calc(c)),
  "domain errors": ["1 / 0", "sqrt(-1)", "log(0)", "exp(1000)", "(-8) ** 0.5", "0 * nothing", "sin("].map((c) => calc(c)),
  "limits": [calc("(".repeat(100) + "1" + ")".repeat(100)), calc(Array(400).fill("1").join("+")), calc("1", { repeat: 5000 })],
  "comparisons": [calc("1 < 2 and not (3 == 4)"), value("a", 1, { unit: "m" }), calc("a > 0"), calc("0.1 + 0.2 == 0.3")],
  "indexed": [value("w1", 3), value("w2", 4), calc("w[1] * w[2]"), calc("w[3]")],
  "repeat": [value("x", 1), calc("x = x - (x*x - 2) / (2*x)", { repeat: 6 })],
  "json tree": [value("p", 2), { op: "eval", expr: { t: "bin", op: "mul", a: { t: "var", name: "p" }, b: { t: "num", v: 21 } } }],
  "rejected commands": [
    { op: "assert", s: "x", r: "value", o: true },
    { op: "assert", s: "1x", r: "value", o: 1 },
    { op: "assert", s: "x", r: "value", o: 1, unit: "parsec" },
    { op: "assert", s: "x", r: "value", o: 1, err: -1 },
    { op: "assert", s: "x", r: "value", o: 1, extra: 1 },
    { op: "eval" },
    { op: "nothing" },
  ],
  "data": [
    value("t", [1, 2, 3, 4], { unit: "s" }),
    value("d", [2.1, 3.9, 6.2, 8], { err: 0.1, unit: "m" }),
    calc("f = fit_line(t, d)"),
    calc("f_slope * 2"),
    calc("mean(d) / mean(t)"),
    calc("fit_curve(d, a*t**2 + b*t, a=0.1, b=1)"),
    calc("t_test(d, 5)"),
    calc("d - 2 * d"),
    calc("d + t"),
    calc("d[9]"),
  ],
  "accents": [value("ángulo", 2), calc("angulo * 3"), value("señal", 1), calc("senal")],
};

/** Formulas from a fixed seed, so that every run compares the same ones. */
export function randomFormulas(count) {
  let state = 20261230;
  const next = (n) => {
    state = (Math.imul(state, 1103515245) + 12345) >>> 0;
    return Math.floor((state / 2 ** 32) * n);
  };
  const number = () => String((next(2_000_001) - 1_000_000) / 10 ** next(6)).replace(/^-(.*)/, "(-$1)");
  const build = (depth) => {
    if (depth === 0 || next(5) === 0) return next(2) ? ["a", "b", "u", "v"][next(4)] : number();
    const kind = next(12);
    if (kind < 8) return `(${build(depth - 1)} ${["+", "-", "*", "/"][next(4)]} ${build(depth - 1)})`;
    if (kind === 8) return `(${build(depth - 1)}) ** ${next(4)}`;
    return `${["sqrt", "sin", "cos", "exp", "log", "tan", "abs", "log10"][next(8)]}(${build(depth - 1)})`;
  };
  const known = [value("a", 2.5), value("b", 0.3, { err: 0.02 }), value("u", 7, { err: 0.1 }), value("v", -1.25)];
  return [...known, ...Array.from({ length: count }, () => calc(build(4)))];
}
