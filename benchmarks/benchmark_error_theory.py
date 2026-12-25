"""Benchmark: Cl(0,0,1) Dual-Number Error Theory vs. Finite Differences & Analytical Ground Truth."""
from __future__ import annotations

import json
import math
import time

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def _fd_rss(fn, vals: dict[str, float], errs: dict[str, float], h: float = 1e-6) -> tuple[float, dict[str, float]]:
    partials = {}
    rss_sq = 0.0
    for k, v in vals.items():
        up = dict(vals, **{k: v + h})
        dn = dict(vals, **{k: v - h})
        df = (fn(up) - fn(dn)) / (2.0 * h)
        partials[k] = df
        rss_sq += (df * errs[k]) ** 2
    return math.sqrt(rss_sq), partials


def main() -> None:
    eng = CGRMEngine(CGRMCompleteModel(dim=32))

    cases = [
        (
            "Ohm's Law Power: P = V^2 / R",
            {"v": (12.0, 0.1), "r": (4.0, 0.05)},
            {
                "t": "bin", "op": "div",
                "a": {"t": "bin", "op": "pow", "a": {"t": "var", "name": "v"}, "b": {"t": "num", "v": 2}},
                "b": {"t": "var", "name": "r"},
            },
            lambda d: (d["v"] ** 2) / d["r"],
            math.sqrt(((2 * 12.0 / 4.0) * 0.1) ** 2 + (((12.0 ** 2) / (4.0 ** 2)) * 0.05) ** 2),
        ),
        (
            "Simple Pendulum: T = 2*pi*sqrt(L/g)",
            {"l": (1.0, 0.002), "g": (9.81, 0.01)},
            {
                "t": "bin", "op": "mul",
                "a": {"t": "num", "v": 2.0 * math.pi},
                "b": {"t": "un", "op": "sqrt", "a": {"t": "bin", "op": "div", "a": {"t": "var", "name": "l"}, "b": {"t": "var", "name": "g"}}},
            },
            lambda d: 2.0 * math.pi * math.sqrt(d["l"] / d["g"]),
            (2.0 * math.pi * math.sqrt(1.0 / 9.81)) * math.sqrt((0.002 / 2.0) ** 2 + (0.01 / (2.0 * 9.81)) ** 2),
        ),
        (
            "Projectile Range: R = v^2 * sin(2*theta) / g",
            {"v": (25.0, 0.3), "theta": (0.6, 0.01), "g": (9.81, 0.01)},
            {
                "t": "bin", "op": "div",
                "a": {
                    "t": "bin", "op": "mul",
                    "a": {"t": "bin", "op": "pow", "a": {"t": "var", "name": "v"}, "b": {"t": "num", "v": 2}},
                    "b": {"t": "un", "op": "sin", "a": {"t": "bin", "op": "mul", "a": {"t": "num", "v": 2}, "b": {"t": "var", "name": "theta"}}},
                },
                "b": {"t": "var", "name": "g"},
            },
            lambda d: (d["v"] ** 2) * math.sin(2.0 * d["theta"]) / d["g"],
            math.sqrt(
                ((2 * 25.0 * math.sin(1.2) / 9.81) * 0.3) ** 2
                + ((2 * (25.0 ** 2) * math.cos(1.2) / 9.81) * 0.01) ** 2
                + ((((25.0 ** 2) * math.sin(1.2)) / (9.81 ** 2)) * 0.01) ** 2
            ),
        ),
        (
            "Radioactive Decay: N = N0 * exp(-lam * t)",
            {"n0": (1000.0, 5.0), "lam": (0.12, 0.003), "t": (8.5, 0.05)},
            {
                "t": "bin", "op": "mul",
                "a": {"t": "var", "name": "n0"},
                "b": {"t": "un", "op": "exp", "a": {"t": "un", "op": "neg", "a": {"t": "bin", "op": "mul", "a": {"t": "var", "name": "lam"}, "b": {"t": "var", "name": "t"}}}},
            },
            lambda d: d["n0"] * math.exp(-d["lam"] * d["t"]),
            math.sqrt(
                (math.exp(-0.12 * 8.5) * 5.0) ** 2
                + ((1000.0 * 8.5 * math.exp(-0.12 * 8.5)) * 0.003) ** 2
                + ((1000.0 * 0.12 * math.exp(-0.12 * 8.5)) * 0.05) ** 2
            ),
        ),
    ]

    print(f"{'FORMULA':<46} | {'VALUE +/- RSS':<22} | {'CGRM ERR':<10} | {'FD(1e-6) ERR':<12} | {'TIME':<8}")
    print("-" * 112)
    for name, params, expr, py_fn, true_rss in cases:
        eng.execute_json(json.dumps({"op": "state", "action": "clear"}))
        vals = {}
        errs = {}
        for k, (v, e) in params.items():
            vals[k] = v
            errs[k] = e
            eng.execute_json(json.dumps({"op": "assert", "s": k, "r": "value", "o": v, "err": e}))

        t0 = time.perf_counter()
        res = eng.execute_json(json.dumps({"op": "eval", "expr": expr}))
        dt_us = (time.perf_counter() - t0) * 1e6

        fd_rss, _ = _fd_rss(py_fn, vals, errs, h=1e-6)
        cgrm_abs_err = abs(res["err_rss"] - true_rss)
        fd_abs_err = abs(fd_rss - true_rss)
        dom = max(res["error_budget"].items(), key=lambda kv: kv[1])[0]
        print(
            f"{name:<46} | {res['value']:9.4f} +/- {res['err_rss']:7.4f} | "
            f"{cgrm_abs_err:10.2e} | {fd_abs_err:12.2e} | {dt_us:6.1f}us (dom={dom})"
        )


if __name__ == "__main__":
    main()
