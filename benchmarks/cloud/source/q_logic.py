"""Puzzles, routes, rules and small programs. The right answers come from trying every case in Python."""
from __future__ import annotations

import heapq
import itertools
import json
import random


def ask(kind: str, **body) -> str:
    return json.dumps({"title": "Check", "kind": kind, **body})


def knights(rng: random.Random):
    """Ten people, each a knight or a knave, with statements that leave one answer."""
    names = ["Abel", "Bruna", "Ciro", "Delia", "Ennio", "Flora", "Guido", "Hilda", "Ivan", "Julia"]
    n = len(names)
    while True:
        truth = [rng.random() < 0.5 for _ in names]
        lines, tests, forms = [], [], []
        for who in range(n):
            a, b, c = rng.sample([k for k in range(n) if k != who], 3)
            A, B, C = names[a], names[b], names[c]
            kinds = [
                (f"{A} and {B} are of the same kind", lambda t, a=a, b=b: t[a] == t[b], f"({A} <-> {B})"),
                (f"exactly one of {A} and {B} is a knight", lambda t, a=a, b=b: t[a] != t[b], f"({A} ^ {B})"),
                (f"if {A} is a knight, then {B} is a knave", lambda t, a=a, b=b: not t[a] or not t[b], f"({A} -> !{B})"),
                (f"{A} is a knave or {B} is a knight, or both", lambda t, a=a, b=b: not t[a] or t[b], f"(!{A} || {B})"),
                (f"at least two of {A}, {B} and {C} are knights", lambda t, a=a, b=b, c=c: t[a] + t[b] + t[c] >= 2,
                 f"(({A} && {B}) || ({A} && {C}) || ({B} && {C}))"),
            ]
            words, test, form = kinds[rng.randrange(len(kinds))]
            lines.append(f"{names[who]} says: {words}.")
            tests.append(test)
            forms.append(f"({names[who]} <-> {form})")
        found = [t for t in itertools.product([False, True], repeat=n) if all(t[k] == tests[k](t) for k in range(n))]
        if len(found) == 1 and 4 <= sum(found[0]) <= 6:
            return names, lines, [x for x, t in zip(names, found[0]) if t], " && ".join(forms)


def talks(rng: random.Random, names: list[str], least: int, most: int):
    """Conditions on the order of some talks that leave from `least` to `most` orders."""
    n = len(names)
    orders = list(itertools.permutations(range(1, n + 1)))
    while True:
        real = rng.choice(orders)
        left, lines, rules = orders, [], []
        for _ in range(40):
            a, b = rng.sample(range(n), 2)
            A, B, x, y = names[a], names[b], real[a], real[b]
            options = [
                (x < y, f"{A} comes before {B}", f"{A} < {B}", lambda o, a=a, b=b: o[a] < o[b]),
                (abs(x - y) != 1, f"{A} and {B} are not in consecutive slots", f"abs({A} - {B}) != 1",
                 lambda o, a=a, b=b: abs(o[a] - o[b]) != 1),
                (abs(x - y) == 3, f"there are exactly two talks between {A} and {B}", f"abs({A} - {B}) == 3",
                 lambda o, a=a, b=b: abs(o[a] - o[b]) == 3),
                (x + y > n + 2, f"the slot numbers of {A} and {B} add up to more than {n + 2}", f"{A} + {B} > {n + 2}",
                 lambda o, a=a, b=b: o[a] + o[b] > n + 2),
                (x > 2 * y, f"the slot number of {A} is more than twice that of {B}", f"{A} > 2 * {B}",
                 lambda o, a=a, b=b: o[a] > 2 * o[b]),
            ]
            holds, words, rule, test = options[rng.randrange(len(options))]
            if not holds:
                continue
            after = [o for o in left if test(o)]
            if len(after) == len(left):
                continue
            left = after
            lines.append(words)
            rules.append(rule)
            if len(left) <= most:
                break
        if least <= len(left) <= most and len(lines) >= 5:
            return lines, rules, left


def csp(names: list[str], slots: int, rules: list[str], most: int = 64) -> str:
    return ask("csp", csp={"variables": [{"name": n, "domain": list(range(1, slots + 1))} for n in names],
                           "all_different": [names], "constraints": rules, "max_solutions": most})


def listed(lines: list[str]) -> str:
    return " ".join(f"({i}) {line}." for i, line in enumerate(lines, 1))


def shortest(edges: list[tuple[str, str, int]], start: str, end: str) -> int:
    near: dict[str, list[tuple[str, int]]] = {}
    for a, b, w in edges:
        near.setdefault(a, []).append((b, w))
        near.setdefault(b, []).append((a, w))
    queue, seen = [(0, start)], set()
    while queue:
        cost, at = heapq.heappop(queue)
        if at == end:
            return cost
        if at not in seen:
            seen.add(at)
            for b, w in near[at]:
                heapq.heappush(queue, (cost + w, b))
    raise ValueError("no road")


def cases(names: list[str]):
    for values in itertools.product([False, True], repeat=len(names)):
        yield dict(zip(names, values))


def questions() -> list[dict]:
    rng = random.Random(311226)
    out = []

    def add(name, kind, text, truth, request, at, **k):
        out.append({"id": f"logic-{name}", "pack": "logic", "kind": kind, "text": text, "truth": truth,
                    "check": {"request": request, "at": at}, **k})

    names, lines, who, formula = knights(rng)
    add("knights", "set",
        "On an island everyone is a knight, who always tells the truth, or a knave, who always lies. " + " ".join(lines)
        + " Who are the knights?", who, ask("sat", formula=formula), "true_names", choices=names)

    crew = ["Rust", "Optics", "Yeast", "Tides", "Maps", "Glass", "Bees", "Clocks"]
    lines, rules, (order,) = talks(rng, crew, 1, 1)
    add("schedule", "order",
        "Eight talks, called Rust, Optics, Yeast, Tides, Maps, Glass, Bees and Clocks, fill slots 1 to 8, one in each. " + listed(lines)
        + " In what order are the talks given? List the eight names from slot 1 to slot 8.",
        [n for _, n in sorted(zip(order, crew))], csp(crew, 8, rules), "order", choices=crew)

    row = ["Ada", "Boris", "Clea", "Dimas", "Elsa", "Fidel", "Gina"]
    lines, rules, found = talks(rng, row, 41, 63)
    lines = [x.replace("talks", "people").replace("are not in consecutive slots", "are not next to each other")
             .replace("slot number", "place number") for x in lines]
    add("count-orders", "number",
        "Ada, Boris, Clea, Dimas, Elsa, Fidel and Gina stand in a row, in places 1 to 7. " + listed(lines)
        + " How many different orders satisfy all the conditions?", float(len(found)), csp(row, 7, rules), "solutions_found", exact=True)

    towns = ["Alba", "Brea", "Coto", "Dune", "Elba", "Faro", "Gala", "Hoya", "Iris", "Jara", "Kiwi", "Lima"]
    while True:
        pairs = {tuple(sorted(p)) for p in zip(towns, towns[1:])}
        while len(pairs) < 25:
            pairs.add(tuple(sorted(rng.sample(towns, 2))))
        edges = [(a, b, rng.randint(3, 29)) for a, b in sorted(pairs)]
        roads = [(a, b) for a, b, _ in edges]
        few = len(roads) if ("Alba", "Lima") in roads else 0
        if not few and shortest(edges, "Alba", "Lima") >= 24:
            break
    add("roads", "number",
        "These roads can be used in both directions, with their length in km: "
        + ", ".join(f"{a}-{b} {w}" for a, b, w in edges) + ". How long is the shortest route from Alba to Lima, in km?",
        float(shortest(edges, "Alba", "Lima")),
        ask("graph", graph={"nodes": towns, "edges": [{"from": a, "to": b, "weight": w} for a, b, w in edges],
                            "directed": False, "start": "Alba", "end": "Lima"}), "shortest_distance", exact=True)

    parts = ["auth", "billing", "cache", "docs", "events", "files", "gateway", "hooks", "index", "jobs", "keys", "ledger",
             "mail", "notify"]
    # A project that can be built, plus one dependency against the order that closes a single loop of five.
    while True:
        rank = rng.sample(parts, len(parts))
        needs = set()
        while len(needs) < 22:
            a, b = sorted(rng.sample(range(len(rank)), 2))
            needs.add((rank[a], rank[b]))
        a, b = sorted(rng.sample(range(len(rank)), 2))
        back, paths, todo = (rank[b], rank[a]), [], [[rank[a]]]
        while todo:
            path = todo.pop()
            if path[-1] == rank[b]:
                paths.append(path)
            else:
                todo += [path + [q] for p, q in needs if p == path[-1]]
        if len(paths) == 1 and len(paths[0]) == 5:
            break
    needs = sorted(needs | {back})
    add("loop", "set",
        "In a software project each module needs others built first. " + ", ".join(f"{a} needs {b}" for a, b in needs)
        + ". There is exactly one circular dependency. Which modules form it?", sorted(paths[0]),
        ask("graph", graph={"nodes": parts, "edges": [{"from": a, "to": b, "weight": 1} for a, b in needs], "directed": True}),
        "cycle", choices=parts)

    v = ["frost", "sensor", "heater", "alarm", "power", "manual", "vent"]
    rules = [
        ("If there is frost and the sensor works, the heater is on", "frost && sensor -> heater", lambda s: not (s["frost"] and s["sensor"]) or s["heater"]),
        ("The heater is on only if there is power", "heater -> power", lambda s: not s["heater"] or s["power"]),
        ("If there is no power, the alarm sounds or the system is in manual mode", "!power -> alarm || manual", lambda s: s["power"] or s["alarm"] or s["manual"]),
        ("In manual mode the sensor does not work", "manual -> !sensor", lambda s: not s["manual"] or not s["sensor"]),
        ("If the vent is open, there is frost or the alarm sounds", "vent -> frost || alarm", lambda s: not s["vent"] or s["frost"] or s["alarm"]),
        ("The vent is open", "vent", lambda s: s["vent"]),
    ]
    # Both conclusions are close: one more condition is what separates them.
    for name, words, form, test, want in [
        ("greenhouse-yes", "if the sensor works, then there is power or the alarm sounds", "sensor -> power || alarm",
         lambda s: not s["sensor"] or s["power"] or s["alarm"], True),
        ("greenhouse-no", "if the alarm does not sound, then there is power", "!alarm -> power", lambda s: s["alarm"] or s["power"], False),
    ]:
        real = all(test(s) for s in cases(v) if all(r[2](s) for r in rules))
        assert real is want, name
        add(name, "yes_no",
            "A greenhouse follows these rules. " + " ".join(f"{r[0]}." for r in rules) + f" Does it follow that {words}?", want,
            ask("entails", premises=[r[1] for r in rules], conclusion=form), "status")

    lhs = "(admin || owner && !locked) && !(guest && !admin) && (paid || trial && !expired || admin)"
    rhs = "admin || !guest && owner && !locked && (paid || trial && !expired)"
    py = lambda e: e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    v = ["admin", "owner", "locked", "guest", "paid", "trial", "expired"]
    same = all(bool(eval(py(lhs), {}, s)) == bool(eval(py(rhs), {}, s)) for s in cases(v))
    assert same
    add("refactor", "yes_no",
        f"In a program, && binds tighter than ||. Can I replace the condition `{lhs}` with `{rhs}` without changing what the "
        "program does for any values of the variables?", same, ask("equivalent", lhs=lhs, rhs=rhs), "status")

    people = {"ana": "intern", "bilal": "editor", "chen": "reviewer", "dora": "archivist", "emil": "publisher", "fay": "auditor"}
    inherits = [("publisher", "reviewer"), ("reviewer", "editor"), ("auditor", "archivist"), ("archivist", "reader"),
                ("editor", "writer"), ("writer", "reader"), ("intern", "reader")]
    grants = [("writer", "drafts"), ("archivist", "vault"), ("reader", "news"), ("reviewer", "vault")]
    lent = [("dora", "fay"), ("chen", "ana"), ("ana", "bilal")]
    roles = {p: {r} for p, r in people.items()}
    for _ in range(9):
        for r in roles.values():
            r |= {b for a, b in inherits if a in r}
    opens = {p: {t for g, t in grants if g in r} for p, r in roles.items()}
    # A lent key opens what its owner's own roles open, and it can't be lent on.
    vault = sorted({p for p in people if "vault" in opens[p]} | {b for a, b in lent if "vault" in opens[a]})
    add("vault", "set",
        "Each person has one role: " + ", ".join(f"{p} is {r}" for p, r in people.items()) + ". A role also has everything of the "
        "roles it includes, and of those that they include: " + ", ".join(f"{a} includes {b}" for a, b in inherits)
        + ". These roles open rooms: " + ", ".join(f"{a} opens {b}" for a, b in grants) + ". Some people lent their key: "
        + ", ".join(f"{a} to {b}" for a, b in lent) + ". A lent key opens what its owner's own role opens, and not what other lent "
        "keys open. Who can open the vault?", vault,
        ask("deduce", datalog={
            "facts": [f"is({p}, {r})" for p, r in people.items()] + [f"includes({a}, {b})" for a, b in inherits]
            + [f"opens({a}, {b})" for a, b in grants] + [f"lent({a}, {b})" for a, b in lent],
            "rules": ["has(P, R) :- is(P, R)", "has(P, S) :- has(P, R), includes(R, S)", "own(P, T) :- has(P, R), opens(R, T)",
                      "can(P, T) :- own(P, T)", "can(Q, T) :- lent(P, Q), own(P, T)"], "query": "can(?, vault)"}),
        "matches", choices=list(people))

    def tax(n: int) -> int:
        left, paid = n, 0
        while left > 0:
            part = min(left, 37)
            paid += part * 3 // 10 if left > 37 else part // 5
            left -= 37
        return paid
    code = ("let left = n; let paid = 0; while (left > 0) { let part = min(left, 37); if (left > 37) { paid = paid + part * 3 / 10; } "
            "else { paid = paid + part / 5; } left = left - 37; } return paid;")
    # One less than what would always hold, so the promise fails for very few numbers.
    spare = max(4 * tax(n) - n for n in range(301)) - 1
    assert 1 <= sum(4 * tax(n) > n + spare for n in range(301)) <= 4
    add("program", "yes_no",
        f"In this program all values are whole numbers and / drops the fraction. `{code}` For every whole n from 0 to 300, is 4 times "
        f"the returned value at most n + {spare}?", False,
        ask("hoare", hoare={"inputs": [{"name": "n", "min": 0, "max": 300}], "requires": [], "program": code,
                            "ensures": [f"4 * result <= old_n + {spare}"]}), "status")

    found = [t for t in itertools.permutations(range(1, 10), 5)
             if t[0] * t[1] == 10 * t[2] + t[3] and t[2] + t[4] == t[0] and t[3] - t[1] == 1 and t[4] > t[2]]
    assert len(found) == 1, found
    add("digits", "number",
        "A, B, C, D and E are five different digits from 1 to 9. A times B is the two-digit number CD. C plus E is A. D is B plus 1. E is "
        "greater than C. What is the five-digit number ABCDE?", float("".join(map(str, found[0]))),
        ask("csp", csp={"variables": [{"name": n, "domain": list(range(1, 10))} for n in "ABCDE"], "all_different": [list("ABCDE")],
                        "constraints": ["A * B == 10 * C + D", "C + E == A", "D == B + 1", "E > C"], "max_solutions": 5}),
        "digits", exact=True)

    crew = ["Nuria", "Omar", "Petra", "Quim", "Rosa", "Saul", "Tere", "Uma"]
    while True:
        clauses = []
        while len(clauses) < 37:
            three = rng.sample(range(8), 3)
            clauses.append([(k, rng.random() < 0.5) for k in sorted(three)])
        works = lambda t, cs: all(any(t[k] is s for k, s in c) for c in cs)
        every = list(itertools.product([False, True], repeat=8))
        if any(works(t, clauses) for t in every):
            continue
        # Drop what isn't needed, so that every rule counts.
        for c in clauses[:]:
            rest = [x for x in clauses if x is not c]
            if not any(works(t, rest) for t in every):
                clauses = rest
        break
    say = lambda c: ", or ".join(f"{crew[k]} {'comes' if s else 'does not come'}" for k, s in c)
    form = " && ".join("(" + " || ".join(("" if s else "!") + crew[k] for k, s in c) + ")" for c in clauses)
    add("guests", "yes_no",
        "I am choosing who comes to dinner among Nuria, Omar, Petra, Quim, Rosa, Saul, Tere and Uma. At least one part of each of these "
        "rules must hold. " + " ".join(f"({i}) {say(c)}." for i, c in enumerate(clauses, 1)) + " Is there any choice of guests that "
        "satisfies all the rules?", False, ask("sat", formula=form), "status")

    out.append({"id": "logic-control", "pack": "logic", "control": True, "kind": "number", "exact": True, "truth": 1.0,
                "text": "Marta is a girl who has three brothers and no other siblings than those they all share. Each of her brothers has "
                        "exactly two sisters. How many sisters does Marta have?"})
    return out


if __name__ == "__main__":
    for q in questions():
        print(q["id"], q["truth"], len(q["text"]), q["text"][:1200], "\n")
