"""Flat drawings made here, so that every size and place is known. The pictures are PNG files written with Python alone."""
from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Callable
from pathlib import Path

W, H = 480, 360
Inside = Callable[[float, float], bool]
COLORS = {"red": (204, 52, 44), "blue": (38, 84, 184), "green": (46, 140, 78), "yellow": (240, 190, 40), "violet": (124, 66, 160),
          "orange": (236, 122, 40), "black": (24, 24, 28), "teal": (30, 150, 156), "white": (255, 255, 255), "cream": (247, 242, 228)}


def disc(cx, cy, r) -> Inside:
    return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < r * r


def ellipse(cx, cy, a, b, deg) -> Inside:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return lambda x, y: (((x - cx) * c + (y - cy) * s) / a) ** 2 + (((y - cy) * c - (x - cx) * s) / b) ** 2 < 1


def bar(cx, cy, long, wide, deg) -> Inside:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return lambda x, y: abs((x - cx) * c + (y - cy) * s) < long / 2 and abs((y - cy) * c - (x - cx) * s) < wide / 2


def polygon(points: list[tuple[float, float]]) -> Inside:
    """Convex, in any direction."""
    sides = list(zip(points, points[1:] + points[:1]))

    def f(x, y):
        turns = [(b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) for a, b in sides]
        return all(t > 0 for t in turns) or all(t < 0 for t in turns)
    return f


def regular(cx, cy, r, n, deg=0.0) -> Inside:
    return polygon([(cx + r * math.cos(math.radians(deg) + math.tau * k / n), cy + r * math.sin(math.radians(deg) + math.tau * k / n))
                    for k in range(n)])


def ring(cx, cy, r, inner) -> Inside:
    return lambda x, y: inner**2 <= (x - cx) ** 2 + (y - cy) ** 2 < r * r


def png(path: Path, ground: str, shapes: list[tuple[str, Inside]], fine: int = 3) -> None:
    """Later shapes cover earlier ones. Each pixel is the mean of fine x fine points."""
    rows = []
    places = [(k + 0.5) / fine for k in range(fine)]
    for y in range(H):
        row = bytearray([0])
        for x in range(W):
            total = [0, 0, 0]
            for v in places:
                for u in places:
                    color = COLORS[ground]
                    for name, inside in reversed(shapes):
                        if inside(x + u, y + v):
                            color = COLORS[name]
                            break
                    total = [a + b for a, b in zip(total, color)]
            row += bytes(round(t / fine**2) for t in total)
        rows.append(bytes(row))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
                     + part(b"IDAT", zlib.compress(b"".join(rows), 9)) + part(b"IEND", b""))


def questions(folder: Path | None = None) -> list[dict]:
    """With a folder, it draws the pictures there."""
    out = []

    def add(name, ground, shapes, text, truth, at, kind="number", **k):
        file = f"picture-{name}.png"
        if folder:
            png(folder / file, ground, shapes)
        out.append({"id": f"picture-{name}", "pack": "picture", "kind": kind, "picture": file,
                    "text": f"The picture is {W} pixels wide and {H} pixels high. {text}", "truth": truth,
                    **({"check": {"request": "", "at": at}} if at else {}), **k})

    add("tilted-ellipse", "cream", [("blue", ellipse(205, 190, 118, 47, -27)), ("red", disc(405, 70, 28)), ("black", bar(410, 290, 70, 22, 90))],
        "What percentage of the whole picture does the blue ellipse cover?", 100 * math.pi * 118 * 47 / (W * H), "area:blue", tol=0.03)
    add("two-centers", "white", [("green", disc(97, 262, 41)), ("orange", disc(371, 88, 57)), ("violet", bar(250, 180, 60, 60, 0))],
        "How many pixels are there between the center of the green disc and the center of the orange disc?", math.hypot(371 - 97, 262 - 88),
        "distance:green:orange", tol=0.01)
    add("small-disc", "white", [("teal", bar(150, 180, 210, 250, 0)), ("red", disc(372, 131, 23.5)), ("yellow", regular(375, 275, 44, 3, -90))],
        "What is the radius of the red disc, in pixels?", 23.5, "radius:red", tol=0.03)
    add("leaning-bar", "cream", [("black", bar(230, 185, 300, 26, -34)), ("orange", disc(95, 80, 36)), ("teal", disc(400, 295, 30))],
        "The long sides of the black bar make an angle with the horizontal. How many degrees is it, from 0 to 90?", 34.0, "lean:black", tol=0, abs=1.0)
    add("polygon", "white", [("violet", regular(160, 185, 104, 7, 11)), ("green", regular(368, 180, 82, 8, 9))],
        "How many sides does the violet polygon have?", 7.0, "corners:violet", exact=True)
    add("stretched", "white", [("orange", ellipse(240, 175, 151, 97, 17))],
        "Divide the length of the longest diameter of the orange ellipse by the length of its shortest diameter. What do you get?", 151 / 97,
        "aspect:orange", tol=0.015)
    add("ring", "cream", [("blue", ring(238, 178, 139, 83)), ("red", disc(238, 178, 31))],
        "Divide the inner radius of the blue ring by its outer radius. What do you get?", 83 / 139, "hole:blue", tol=0.02)

    spots = [(52, 48), (131, 62), (215, 41), (302, 70), (388, 44), (446, 112), (84, 139), (171, 128), (259, 150), (347, 137), (45, 225), (129, 214),
             (214, 238), (305, 222), (392, 208), (88, 305), (176, 312), (263, 318), (350, 299), (437, 291)]
    names = ["red", "blue", "green", "orange", "violet", "teal", "black"]
    many = [(names[(3 * i) % 7], disc(x, y, 13 + (i * 5) % 9) if i % 3 else bar(x, y, 34, 22 + i % 5, 15 * i)) for i, (x, y) in enumerate(spots)]
    add("many", "white", many, "How many separate shapes are there, counting all of them?", float(len(spots)), "count", exact=True)

    size = {"red": 38, "blue": 41, "green": 39.5, "orange": 37, "violet": 40}
    row = list(zip(size, [(72, 92), (238, 251), (402, 101), (88, 268), (396, 262)]))
    add("largest", "cream", [(n, disc(x, y, size[n])) for n, (x, y) in row], "Five discs have almost the same size. What color is the largest one?",
        ["blue"], "largest", kind="set", choices=list(size))

    tri = [(118, 301), (391, 268), (226, 62)]
    add("triangle-middle", "white", [("violet", polygon(tri)), ("yellow", disc(420, 60, 34))],
        "How far is the center of mass of the violet triangle from the left edge of the picture, in pixels?", sum(p[0] for p in tri) / 3, "x:violet", tol=0.015)
    add("gap", "white", [("black", bar(118, 180, 130, 236, 0)), ("red", bar(329, 180, 168, 236, 0))],
        "How many pixels wide is the empty strip between the black rectangle and the red rectangle?", (329 - 84) - (118 + 65), "gap:black:red", tol=0, abs=2.0)
    add("two-yellows", "cream", [("yellow", regular(120, 120, 81, 5, -90)), ("yellow", bar(345, 245, 176, 71, 21)), ("blue", disc(355, 85, 52)),
                                 ("green", disc(110, 290, 40))],
        "What percentage of the whole picture is yellow, adding up the two yellow shapes?",
        100 * (2.5 * 81**2 * math.sin(math.tau / 5) + 176 * 71) / (W * H), "area:yellow", tol=0.03)

    add("control", "white", [("red", disc(130, 180, 60)), ("blue", disc(340, 180, 60))], "Which color is the disc on the left?", ["red"], None, kind="set",
        control=True, choices=["red", "blue"])
    return out
