"""Is a drawing faithful to its data? The same check for a picture that a model wrote and for one that a backpack drew.

Nobody says where the axes are. The check looks for a horizontal and a vertical scale that put a circle on every reading, and then
sees whether some line of the drawing goes where the fitted line should. Colors, texts and taste don't count.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

Point = tuple[float, float]
Matrix = tuple[float, float, float, float, float, float]
SAME: Matrix = (1, 0, 0, 1, 0, 0)
MAX_BYTES = 2_000_000
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _mul(m: Matrix, n: Matrix) -> Matrix:
    a, b, c, d, e, f = m
    g, h, i, j, k, l = n
    return a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * l + e, b * k + d * l + f


def _apply(m: Matrix, p: Point) -> Point:
    return m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]


def _transform(text: str) -> Matrix:
    out = SAME
    for name, inner in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        v = [float(x) for x in re.findall(_NUM, inner)]
        if name == "translate":
            step = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0)
        elif name == "scale":
            step = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "matrix":
            step = tuple(v)
        elif name == "rotate":
            c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            x, y = v[1:3] if len(v) > 2 else (0, 0)
            step = (c, s, -s, c, x - c * x + s * y, y - s * x - c * y)
        else:
            raise ValueError(f"transform {name}")
        out = _mul(out, step)
    return out


def _path(d: str) -> list[list[Point]]:
    """The pieces of a path as points. Curves are followed at 12 places."""
    tokens = re.findall(rf"[MmLlHhVvCcSsQqTtAaZz]|{_NUM}", d)
    out: list[list[Point]] = []
    at, start, ctrl, i, op = (0.0, 0.0), (0.0, 0.0), None, 0, ""

    def take(n: int) -> list[float]:
        nonlocal i
        v = [float(t) for t in tokens[i:i + n]]
        if len(v) < n:
            raise ValueError("path")
        i += n
        return v

    while i < len(tokens):
        if tokens[i].isalpha():
            op = tokens[i]
            i += 1
        elif not op:
            raise ValueError("path")
        rel, kind = op.islower(), op.upper()
        ox, oy = at if rel else (0.0, 0.0)
        if kind == "Z":
            if out:
                out[-1].append(start)
            at, ctrl, op = start, None, ""
            continue
        if kind == "M":
            x, y = take(2)
            at = start = (ox + x, oy + y)
            out.append([at])
            op, ctrl = ("l" if rel else "L"), None
            continue
        if not out:
            raise ValueError("path")
        bend = None
        if kind == "H":
            end = (ox + take(1)[0], at[1])
        elif kind == "V":
            end = (at[0], oy + take(1)[0])
        elif kind in "LT":
            x, y = take(2)
            end = (ox + x, oy + y)
            if kind == "T":
                bend = (2 * at[0] - ctrl[0], 2 * at[1] - ctrl[1]) if ctrl else at
        elif kind == "A":
            # The chord is enough: no curve of a formula is drawn with arcs.
            v = take(7)
            end = (ox + v[5], oy + v[6])
        else:
            v = take({"C": 6, "S": 4, "Q": 4}[kind])
            pts = [(ox + a, oy + b) for a, b in zip(v[::2], v[1::2])]
            end = pts[-1]
            if kind == "Q":
                bend = pts[0]
            else:
                p1 = pts[0] if kind == "C" else ((2 * at[0] - ctrl[0], 2 * at[1] - ctrl[1]) if ctrl else at)
                p2 = pts[-2]
                for k in range(1, 12):
                    t = k / 12
                    w = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
                    out[-1].append(tuple(sum(a * p[n] for a, p in zip(w, (at, p1, p2, end))) for n in (0, 1)))
                ctrl = p2
                out[-1].append(end)
                at = end
                continue
        if bend:
            for k in range(1, 12):
                t = k / 12
                out[-1].append(tuple((1 - t) ** 2 * at[n] + 2 * t * (1 - t) * bend[n] + t * t * end[n] for n in (0, 1)))
        ctrl = bend
        out[-1].append(end)
        at = end
    return out


def read(svg: str) -> tuple[list[Point], list[list[Point]]]:
    """The centers of the circles and the points of every line."""
    if len(svg) > MAX_BYTES or "<!DOCTYPE" in svg or "<!ENTITY" in svg:
        raise ValueError("The picture can't be read.")
    circles: list[Point] = []
    lines: list[list[Point]] = []

    def walk(el: ET.Element, m: Matrix) -> None:
        tag = el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""
        if tag in ("defs", "clipPath", "mask", "marker", "symbol", "pattern", "style", "script", "text", "title", "desc"):
            return
        m = _mul(m, _transform(el.get("transform", "")))
        num = lambda k: float(re.match(_NUM, el.get(k, "0").strip())[0])
        if tag in ("circle", "ellipse"):
            circles.append(_apply(m, (num("cx"), num("cy"))))
        elif tag == "line":
            lines.append([_apply(m, (num("x1"), num("y1"))), _apply(m, (num("x2"), num("y2")))])
        elif tag in ("polyline", "polygon"):
            v = [float(x) for x in re.findall(_NUM, el.get("points", ""))]
            lines.append([_apply(m, p) for p in zip(v[::2], v[1::2])])
        elif tag == "path":
            lines.extend([_apply(m, p) for p in piece] for piece in _path(el.get("d", "")))
        for child in el:
            walk(child, m)

    # HTML names such as &nbsp; don't exist in XML and a browser shows the picture all the same.
    walk(ET.fromstring(re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", svg)), SAME)
    return circles, [p for p in lines if len(p) > 1]


def _scale(data: list[Point], circles: list[Point]) -> tuple[float, float, float, float] | None:
    """px = a*x + b and py = c*y + d that put a circle on every reading, within 1 % of the size of the plot."""
    lo, hi = min(range(len(data)), key=lambda i: data[i][0]), max(range(len(data)), key=lambda i: data[i][0])
    low, high = min(range(len(data)), key=lambda i: data[i][1]), max(range(len(data)), key=lambda i: data[i][1])
    (x0, _), (x1, _), (_, y0), (_, y1) = data[lo], data[hi], data[low], data[high]
    xs, ys = sorted({round(c[0], 3) for c in circles}), sorted({round(c[1], 3) for c in circles})
    for p0 in xs:
        for p1 in xs:
            if p1 - p0 < 20:
                continue
            a = (p1 - p0) / (x1 - x0)
            b = p0 - a * x0
            near_x = 0.01 * (p1 - p0)
            # The circles that can belong to each reading, by their place across.
            columns = [[c[1] for c in circles if abs(c[0] - a * x - b) <= near_x] for x, _ in data]
            if not all(columns):
                continue
            for q0 in columns[low]:
                for q1 in columns[high]:
                    if q0 - q1 < 20:
                        continue
                    c = (q1 - q0) / (y1 - y0)
                    d = q0 - c * y0
                    near_y = 0.01 * (q0 - q1)
                    if all(any(abs(q - c * y - d) <= near_y for q in column) for (_, y), column in zip(data, columns)):
                        return a, b, c, d
    return None


def _between(curve: list[Point], x: float) -> float | None:
    """Height of a finely sampled curve at x."""
    if not curve[0][0] - 1e-9 <= x <= curve[-1][0] + 1e-9:
        return None
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
    return curve[-1][1]


def _follows(line: list[Point], curve: list[Point], slack: float) -> bool:
    """`line` is in the units of the data. It must cover the curve and stay on it, also between its points."""
    pts = sorted(line)
    x0, x1 = curve[0][0], curve[-1][0]
    if pts[0][0] > x0 + 0.05 * (x1 - x0) or pts[-1][0] < x1 - 0.05 * (x1 - x0):
        return False
    # A long straight line needs its middle checked and a short piece doesn't.
    for k in range(61):
        x = x0 + (x1 - x0) * k / 60
        got = _between(pts, x) if pts[0][0] <= x <= pts[-1][0] else None
        if got is not None and abs(got - _between(curve, x)) > slack:
            return False
    return True


def check(svg: str, data: list[Point] | None, curve: list[Point], bars: list[float] | None = None) -> str:
    """An empty text when the drawing is faithful, or what is wrong with it."""
    try:
        circles, lines = read(svg)
    except (ET.ParseError, ValueError, TypeError, IndexError) as e:
        return f"unreadable: {e}"
    ys = [y for _, y in curve] + [y for _, y in data or []]
    slack = 0.02 * (max(ys) - min(ys))
    if data:
        scale = _scale(data, circles) if len(circles) >= len(data) else None
        if not scale:
            return "the circles are not where the readings are"
        a, b, c, d = scale
        back = lambda p: ((p[0] - b) / a, (p[1] - d) / c)
        plain = [[back(p) for p in line] for line in lines]
        if not any(_follows(line, curve, slack) for line in plain):
            return "no line is where the fit is"
        if bars:
            for (x, y), e in zip(data, bars):
                near = 0.01 * (max(p[0] for p in data) - min(p[0] for p in data))
                ends = lambda line: (min(p[1] for p in line), max(p[1] for p in line))
                if not any(all(abs(p[0] - x) < near for p in line) and abs(ends(line)[0] - y + e) < slack / 2 and abs(ends(line)[1] - y - e) < slack / 2
                           for line in plain):
                    return "an error bar is missing or has another size"
        return ""
    # With no readings, the line itself gives the scale: its ends are the ends of the range.
    x0, x1 = curve[0][0], curve[-1][0]
    for line in lines:
        left, right = min(p[0] for p in line), max(p[0] for p in line)
        if right - left < 20 or len(line) < 8:
            continue
        a = (right - left) / (x1 - x0)
        pts = [((p[0] - left) / a + x0, p[1]) for p in line]
        want = [_between(curve, min(max(p[0], x0), x1)) for p in pts]
        n = len(pts)
        mw, mp = sum(want) / n, sum(p[1] for p in pts) / n
        sww = sum((w - mw) ** 2 for w in want)
        c = sum((w - mw) * (p[1] - mp) for w, p in zip(want, pts)) / sww if sww else 0
        if c >= 0 or abs(c) * (max(want) - min(want)) < 20:
            continue
        d = mp - c * mw
        if _follows([(x, (y - d) / c) for x, y in pts], curve, slack):
            return ""
    return "no line follows the curve"
