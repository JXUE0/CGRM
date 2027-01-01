"""Volumes, balance points and inertia of solids. The right answers come from adding up straight chords in Python.

Every shape says where a line parallel to its z axis enters and leaves it, which is exact. Unions and cuts are operations on
those intervals, and only x and y are sampled.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable

Spans = list[tuple[float, float]]
Shape = Callable[[float, float], Spans]


def union(*shapes: Shape) -> Shape:
    def f(x, y):
        out: Spans = []
        for a, b in sorted(s for g in shapes for s in g(x, y)):
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return out
    return f


def cut(base: Shape, *tools: Shape) -> Shape:
    tool = union(*tools)

    def f(x, y):
        out = []
        holes = None
        for a, b in base(x, y):
            holes = tool(x, y) if holes is None else holes
            for c, d in holes:
                if d <= a or c >= b:
                    continue
                if c > a:
                    out.append((a, c))
                a = max(a, d)
                if a >= b:
                    break
            if a < b:
                out.append((a, b))
        return out
    return f


def common(p: Shape, q: Shape) -> Shape:
    return lambda x, y: [(max(a, c), min(b, d)) for a, b in p(x, y) for c, d in q(x, y) if max(a, c) < min(b, d)]


def at(shape: Shape, dx: float, dy: float, dz: float) -> Shape:
    return lambda x, y: [(a + dz, b + dz) for a, b in shape(x - dx, y - dy)]


def box(sx, sy, sz) -> Shape:
    return lambda x, y: [(-sz / 2, sz / 2)] if abs(x) < sx / 2 and abs(y) < sy / 2 else []


def sphere(r) -> Shape:
    def f(x, y):
        d = r * r - x * x - y * y
        return [(-math.sqrt(d), math.sqrt(d))] if d > 0 else []
    return f


def rod_z(r, h) -> Shape:
    return lambda x, y: [(-h / 2, h / 2)] if x * x + y * y < r * r else []


def rod_y(r, h) -> Shape:
    return lambda x, y: [(-math.sqrt(r * r - x * x), math.sqrt(r * r - x * x))] if abs(x) < r and abs(y) < h / 2 else []


def rod_x(r, h) -> Shape:
    return lambda x, y: [(-math.sqrt(r * r - y * y), math.sqrt(r * r - y * y))] if abs(y) < r and abs(x) < h / 2 else []


def cone_y(bottom, top, h) -> Shape:
    """Its base is at y = -h/2."""
    def f(x, y):
        if abs(y) >= h / 2:
            return []
        r = bottom + (top - bottom) * (y / h + 0.5)
        return [(-math.sqrt(r * r - x * x), math.sqrt(r * r - x * x))] if abs(x) < r else []
    return f


def torus_y(major, minor) -> Shape:
    def f(x, y):
        d = minor * minor - y * y
        if d <= 0:
            return []
        out, inn = major + math.sqrt(d), major - math.sqrt(d)
        if abs(x) >= out:
            return []
        far = math.sqrt(out * out - x * x)
        if abs(x) >= inn:
            return [(-far, far)]
        near = math.sqrt(inn * inn - x * x)
        return [(-far, -near), (near, far)]
    return f


def slanted_rod(r, tilt_deg) -> Shape:
    """An endless rod along y, turned about the z axis."""
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))

    def f(x, y):
        u = x * c + y * s
        return [(-math.sqrt(r * r - u * u), math.sqrt(r * r - u * u))] if abs(u) < r else []
    return f


def measure(shape: Shape, half_x: float, half_y: float, n: int = 300) -> dict[str, float]:
    """Volume, center and second moments, with four Gauss points in each cell."""
    hx, hy, g = 2 * half_x / n, 2 * half_y / n, 0.5 / math.sqrt(3)
    v = mx = my = mz = ixx = iyy = izz = 0.0
    for i in range(n):
        for a in (0.5 - g, 0.5 + g):
            x = -half_x + (i + a) * hx
            for j in range(n):
                for b in (0.5 - g, 0.5 + g):
                    y = -half_y + (j + b) * hy
                    for p, q in shape(x, y):
                        L, m2 = q - p, (q**3 - p**3) / 3
                        v += L
                        mx += x * L
                        my += y * L
                        mz += (q * q - p * p) / 2
                        ixx += y * y * L + m2
                        iyy += x * x * L + m2
                        izz += (x * x + y * y) * L
    k = hx * hy / 4
    return {"v": v * k, "x": mx / v, "y": my / v, "z": mz / v, "ixx": ixx * k, "iyy": iyy * k, "izz": izz * k}


def ask(root: dict, material: str = "pla", resolution: int = 120) -> str:
    return json.dumps({"title": "Check", "resolution": resolution, "material": material, "root": root})


def P(op: str, translate=None, rotate=None, **k) -> dict:
    out = {"op": op, **k}
    if translate:
        out["translate"] = list(translate)
    if rotate:
        out["rotate_deg"] = list(rotate)
    return out


def questions() -> list[dict]:
    out = []

    def add(name, text, truth, request, field, **k):
        out.append({"id": f"solid-{name}", "pack": "solid", "kind": "number", "text": text, "truth": truth, "tol": 0.01,
                    "check": {"request": request, "at": field}, **k})

    m = measure(union(rod_x(20, 100), rod_y(13, 110)), 50, 55)
    add("crossing-pipes",
        "Two solid rods cross at right angles and their axes meet at their middles. One is 40 mm in diameter and 100 mm long, the other 26 mm "
        "in diameter and 110 mm long. They are fused into one piece. What is its volume in cm^3?", m["v"] / 1000,
        ask(P("union", children=[P("cylinder", None, (0, 0, 90), radius=20, height=100), P("cylinder", radius=13, height=110)])), "volume_cm3")

    m = measure(cut(sphere(30), at(rod_y(9, 80), 12, 0, 0)), 30, 30)
    add("drilled-ball",
        "A ball of 60 mm in diameter has a straight round hole of 18 mm in diameter all the way through. The axis of the hole passes 12 mm from "
        "the center of the ball. What volume of material is left, in cm^3?", m["v"] / 1000,
        ask(P("subtract", children=[P("sphere", radius=30), P("cylinder", (12, 0, 0), radius=9, height=80)])), "volume_cm3")

    m = measure(cut(torus_y(40, 12), at(box(200, 60, 200), 0, 35, 0)), 52, 12)
    add("cut-ring",
        "A ring has the shape of a torus: its tube is 24 mm in diameter and the center of the tube is 40 mm from the axis. It lies flat, and "
        "everything more than 5 mm above its middle plane is cut away. What is the volume of what is left, in cm^3?", m["v"] / 1000,
        ask(P("subtract", children=[P("torus", major_radius=40, minor_radius=12), P("box", (0, 35, 0), size=[200, 60, 200])])), "volume_cm3")

    m = measure(cut(cone_y(32, 14, 60), at(sphere(16), 0, -30, 0), rod_y(5, 90)), 32, 30)
    add("lamp-foot",
        "A lamp foot is a cone cut at the top: 64 mm in diameter at the base, 28 mm at the top and 60 mm high. A hole of 10 mm in diameter goes "
        "through it along its axis, and a hollow in the shape of half a ball of 32 mm in diameter is carved in the middle of its base. The "
        "material is uniform. How high above the base is its center of mass, in mm?", m["y"] + 30,
        ask(P("subtract", children=[P("cone", radius_bottom=32, radius_top=14, height=60), P("sphere", (0, -30, 0), radius=16),
                                    P("cylinder", radius=5, height=90)])), "com_y_plus_30")

    bars = union(rod_x(10, 70), rod_y(10, 70), rod_z(10, 70))
    m = measure(cut(bars, sphere(12)), 35, 35)
    add("hollow-jack",
        "Three rods of 20 mm in diameter and 70 mm long cross at right angles at their middles, along three perpendicular axes, and form one "
        "piece. A ball of 24 mm in diameter is then hollowed out at the crossing. How much material is left, in cm^3?", m["v"] / 1000,
        ask(P("subtract", children=[P("union", children=[P("cylinder", radius=10, height=70), P("cylinder", None, (90, 0, 0), radius=10, height=70),
                                                         P("cylinder", None, (0, 0, 90), radius=10, height=70)]), P("sphere", radius=12)])), "volume_cm3")

    six = [at(rod_z(11, 15), 14 * math.cos(math.radians(60 * k)), 14 * math.sin(math.radians(60 * k)), 0) for k in range(6)]
    m = measure(union(*six), 25, 25)
    add("flower-knob",
        "A knob 15 mm thick is made of six upright cylinders of 22 mm in diameter, fused together. Their axes are evenly spread on a circle of 14 "
        "mm in radius. What is the volume of the knob, in cm^3? The middle is filled only where the cylinders reach.", m["v"] / 1000,
        ask(P("polar_array", count=6, array_radius=14, axis="y", children=[P("cylinder", radius=11, height=15)])), "volume_cm3")

    # The slanted hole leaves the plate through its two large faces, so its volume is exact.
    m = measure(cut(box(90, 24, 50), slanted_rod(8, 35), at(rod_z(6, 80), 32, 0, 0)), 45, 12)
    add("slanted-hole",
        "An aluminium block (2.70 g/cm^3) measures 90 mm in x, 24 mm in y and 50 mm in z. A round hole of 16 mm in diameter goes through it from the "
        "bottom face to the top face, passing through the center of the block and leaning 35 degrees from the vertical y axis towards x. "
        "Another hole of 12 mm in diameter goes through along z, with its axis at x = 32 mm, y = 0, measured from the center. What does the "
        "block weigh, in g?", m["v"] / 1000 * 2.70,
        ask(P("subtract", children=[P("box", size=[90, 24, 50]), P("cylinder", None, (0, 0, 35), radius=8, height=120),
                                    P("cylinder", (32, 0, 0), (90, 0, 0), radius=6, height=80)]), "aluminum_6061"), "estimated_mass_g")

    steel, alu = 7.93e-3, 2.70e-3
    a = measure(cut(box(80, 20, 40), at(rod_y(7, 40), 15, 0, 0)), 40, 10)
    b = measure(rod_y(7, 90), 7, 45)
    ma, mb = a["v"] * alu, b["v"] * steel
    add("post-on-base",
        "An aluminium base (2.70 g/cm^3) of 80 x 40 mm and 20 mm thick lies flat. A vertical through hole of 14 mm in diameter has its axis 15 mm from the center "
        "of the base, along the 80 mm side. A steel rod (7.93 g/cm^3) of 14 mm in diameter and 90 mm long fills that hole, with its lower end level "
        "with the bottom of the base. How far is the center of mass of the whole from the center of the base, measured along the 80 mm side, in mm?",
        (ma * a["x"] + mb * 15) / (ma + mb),
        json.dumps({"title": "Check", "resolution": 110, "parts": [
            {"name": "base", "material": "aluminum_6061", "root": P("subtract", children=[P("box", size=[80, 20, 40]), P("cylinder", (15, 0, 0), radius=7, height=40)])},
            {"name": "rod", "material": "steel_304", "root": P("cylinder", (15, 35, 0), radius=7, height=90)}]}), "assembly_com_x", tol=0.015)

    m = measure(union(at(sphere(18), -40, 0, 0), at(sphere(18), 40, 0, 0), rod_x(6, 80)), 58, 18)
    add("dumbbell",
        "A steel dumbbell (7.93 g/cm^3) is one piece: two balls of 36 mm in diameter with their centers 80 mm apart, joined by a rod of 12 mm in "
        "diameter that runs from center to center. What is its moment of inertia about an axis through its center of mass and "
        "perpendicular to the rod, in kg m^2?", m["iyy"] * steel * 1e-9,
        ask(P("union", children=[P("sphere", (-40, 0, 0), radius=18), P("sphere", (40, 0, 0), radius=18), P("cylinder", None, (0, 0, 90), radius=6, height=80)]),
            "steel_304"), "inertia_y")

    m = measure(common(sphere(25), union(box(100, 100, 24), box(100, 24, 100))), 25, 25)
    add("ball-in-cross",
        "A ball of 50 mm in diameter is centered in a cross made of two endless slabs, both 24 mm thick: one between z = -12 and z = 12, the other "
        "between y = -12 and y = 12. The part of the ball that is inside at least one of the slabs is kept. What is its volume, in cm^3?", m["v"] / 1000,
        ask(P("intersect", children=[P("sphere", radius=25), P("union", children=[P("box", size=[100, 100, 24]), P("box", size=[100, 24, 100])])])), "volume_cm3")

    link = union(at(rod_z(16, 12), -30, 0, 0), at(rod_z(11, 12), 30, 0, 0), box(60, 14, 12))
    m = measure(cut(link, at(rod_z(9, 40), -30, 0, 0), at(rod_z(5, 40), 30, 0, 0)), 47, 17)
    add("link",
        "A flat brass link (8.50 g/cm^3) is 12 mm thick. Seen from above it is a disc of 32 mm in diameter and a disc of 22 mm in diameter with their "
        "centers 60 mm apart, joined by a straight bar 14 mm wide that runs from center to center. A hole of 18 mm in diameter goes through the "
        "center of the large disc, and one of 10 mm through the center of the small one. What does the link weigh, in g?", m["v"] / 1000 * 8.50,
        ask(P("subtract", children=[P("union", children=[P("cylinder", (-30, 0, 0), (90, 0, 0), radius=16, height=12), P("cylinder", (30, 0, 0), (90, 0, 0), radius=11, height=12),
                                                         P("box", size=[60, 14, 12])]), P("cylinder", (-30, 0, 0), (90, 0, 0), radius=9, height=40),
                                    P("cylinder", (30, 0, 0), (90, 0, 0), radius=5, height=40)]), "brass"), "estimated_mass_g")

    m = measure(cut(union(rod_y(20, 40), at(sphere(20), 0, 20, 0), at(sphere(20), 0, -20, 0)), at(rod_z(13, 60), 0, 14, 0)), 20, 40)
    add("capsule-eye",
        "A solid capsule stands upright: a cylinder of 40 mm in diameter and 40 mm high with half a ball of the same diameter on each end. A "
        "horizontal round hole of 26 mm in diameter goes all the way through it. The axis of the hole crosses the axis of the capsule 14 mm above "
        "the capsule's center. What volume is left, in cm^3?", m["v"] / 1000,
        ask(P("subtract", children=[P("capsule", radius=20, height=40), P("cylinder", (0, 14, 0), (90, 0, 0), radius=13, height=60)])), "volume_cm3")

    out.append({"id": "solid-control", "pack": "solid", "control": True, "kind": "number", "exact": True, "truth": 18.0,
                "text": "How many edges does a prism with a hexagonal base have, counting all of them?"})
    return out


if __name__ == "__main__":
    ball = measure(sphere(10), 10, 10)
    print("check: a ball", ball["v"] / (4 / 3 * math.pi * 1000), ball["ixx"] / (4 / 3 * math.pi * 1000 * 40))
    for q in questions():
        print(q["id"], q["truth"])
