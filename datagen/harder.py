"""The 8 public families at higher difficulty and with different wording."""
import datetime
import math
from .common import *

LR = "Left and right are from the point of view of the people seated."


def seating_row(n=None):
    n = n or rint(7, 9)
    P = names(n)
    face = pick(["north", "south"])
    sh = P[:]
    random.shuffle(sh)
    truth = {p: i + 1 for i, p in enumerate(sh)}

    def clue(t):
        a, b, c = random.sample(P, 3)
        A, B = t[a], t[b]
        k = rint(0, 9)
        if k == 0:
            return Clue([a], lambda x, A=A: x == A, pick([f"{a} sits {ORD[A]} from the left end.", f"{a} occupies the {ORD[A]} seat from the left end."])) if random.random() < .6 else None
        if k == 1 and A in (1, n):
            return Clue([a], lambda x: x in (1, n), pick([f"{a} sits at one of the two ends of the row.", f"{a} is at an extreme end."]))
        if k == 2 and B - A == 1:
            return Clue([a, b], lambda x, y: y - x == 1, pick([f"{a} sits immediately to the left of {b}.", f"{b} is directly to the right of {a}."]))
        if k in (3, 4) and abs(A - B) > 1:
            d = B - A
            if abs(d) in (2, 3):
                return Clue([a, b], lambda x, y, d=d: y - x == d, f"{a} is seated {ORD[abs(d)]} to the {'left' if d > 0 else 'right'} of {b}.")
        if k == 5 and abs(A - B) > 1:
            m = abs(A - B) - 1
            return Clue([a, b], lambda x, y, m=m: abs(x - y) == m + 1, pick([f"Exactly {NUM[m]} {'person sits' if m == 1 else 'people sit'} between {a} and {b}.", f"There {'is' if m == 1 else 'are'} exactly {NUM[m]} {'person' if m == 1 else 'people'} between {a} and {b}."]))
        if k == 6 and abs(A - B) == 1:
            return Clue([a, b], lambda x, y: abs(x - y) == 1, pick([f"{a} and {b} sit next to each other.", f"{a} is an immediate neighbour of {b}."]))
        if k == 7 and abs(A - B) > 1:
            return Clue([a, b], lambda x, y: abs(x - y) > 1, f"{a} and {b} are not neighbours.")
        if k == 8:
            return Clue([a, b], lambda x, y: x < y, f"{a} sits somewhere to the left of {b}.") if A < B else None
        if k == 9 and A not in (1, n):
            return Clue([a], lambda x: x not in (1, n), f"{a} does not sit at either end.")
        return None
    r = make_csp(P, list(range(1, n + 1)), truth, clue, "seat")
    if not r:
        return None
    clues, L = r
    intro = pick([f"{NUM[n].capitalize()} friends, {join(P)}, are sitting in a row of {n} seats, all facing {face}. {LR}",
                  f"{join(P)} occupy a bench with {n} seats in a single line, everyone facing {face}. {LR}",
                  f"A panel of {NUM[n]} people, {join(P)}, sits in one straight line facing {face}. {LR}"])
    q = intro + "\n\n" + "\n".join(f"{i}. {c.text}" for i, c in enumerate(clues, 1)) + "\n\n"
    steps = [f"Number the seats 1 to {n} from the left end; 'immediately to the left' means one seat number lower."] + L
    steps.append("Arrangement from left to right: " + ", ".join(sorted(P, key=truth.get)) + ".")
    k = rint(0, 3)
    a, b = random.sample(P, 2)
    inv = {v: p for p, v in truth.items()}
    if k == 0:
        s = rint(1, n)
        e = pick(["left", "right"])
        seat = s if e == "left" else n + 1 - s
        w = f"at the extreme {e} end" if s == 1 else f"{ORD[s]} from the {e} end"
        return row("seating", "name", q + f"Who sits {w}?", steps + [f"That is seat {seat}: {inv[seat]}."], inv[seat], diff=4)
    if k == 1:
        m = abs(truth[a] - truth[b]) - 1
        return row("seating", "integer", q + f"How many people sit between {a} and {b}?", steps + [f"{a} is in seat {truth[a]} and {b} is in seat {truth[b]}, so {m} {'person sits' if m == 1 else 'people sit'} between them."], m, diff=4)
    d = pick([1, 2, 3])
    e = pick(["left", "right"])
    s = truth[a] + (d if e == "right" else -d)
    if s not in inv:
        return None
    w = {1: f"immediately to the {e} of", 2: f"second to the {e} of", 3: f"third to the {e} of"}[d]
    return row("seating", "name", q + f"Who sits {w} {a}?", steps + [f"{a} is in seat {truth[a]}, so the required seat is {s}: {inv[s]}."], inv[s], diff=4)


def seating_circle(n=None):
    n = n or pick([6, 7, 8, 8])
    P = names(n)
    out = random.random() < .3
    truth = {p: i for i, p in enumerate(random.sample(P, n))}
    base = P[0]
    truth = {p: (s - truth[base]) % n for p, s in truth.items()}   # base at seat 0, seats go to the right
    even = n % 2 == 0

    def clue(t):
        a, b, c = random.sample(P, 3)
        d = (t[a] - t[b]) % n          # a is d seats to the right of b
        k = rint(0, 5)
        if k == 0 and d in (1, n - 1):
            w = "right" if d == 1 else "left"
            return Clue([a, b], lambda x, y, d=d: (x - y) % n == d, f"{a} is seated immediately to the {w} of {b}.")
        if k in (1, 2) and d in (2, 3, n - 2, n - 3) and 2 * d != n:
            w, m = ("right", d) if d <= 3 else ("left", n - d)
            return Clue([a, b], lambda x, y, d=d: (x - y) % n == d, f"{a} sits {ORD[m]} to the {w} of {b}.")
        if k == 3 and even and d == n // 2:
            return Clue([a, b], lambda x, y: (x - y) % n == n // 2, pick([f"{a} sits directly opposite {b}.", f"{a} and {b} face each other across the table." if not out else f"{a} is diametrically opposite {b}."]))
        if k == 4 and d in (1, n - 1):
            return Clue([a, b], lambda x, y: (x - y) % n in (1, n - 1), f"{a} and {b} are immediate neighbours.")
        if k == 5 and d not in (1, n - 1):
            return Clue([a, b], lambda x, y: (x - y) % n not in (1, n - 1), f"{a} does not sit next to {b}.")
        return None

    fix = Clue([base], lambda x: x == 0, "")
    clues, seen = [], set()
    slots = list(range(n))
    for _ in range(80):
        c = clue(truth)
        if c is None or c.text in seen or any(set(c.people) == set(d.people) for d in clues):
            continue
        seen.add(c.text)
        clues.append(c)
        if len(clues) >= 3 and n_solutions(P, slots, clues + [fix]) == 1:
            break
    else:
        return None
    for c in list(clues):
        r = [d for d in clues if d is not c]
        if n_solutions(P, slots, r + [fix]) == 1:
            clues = r
    if len(clues) > 9:
        return None
    r = deduce(P, slots, clues, "seat", {base: 0})
    if r in ("stuck", None) or r[0] is None:
        return None
    assert r[0] == truth
    f = "facing away from the centre" if out else "facing the centre"
    q = pick([f"{NUM[n].capitalize()} friends, {join(P)}, are sitting around a circular table, equally spaced and all {f}.",
              f"{join(P)} sit at equal distances around a round table, everyone {f}."]) + " Left and right are from each person's own point of view."
    q += "\n\n" + "\n".join(f"{i}. {c.text}" for i, c in enumerate(clues, 1)) + "\n\n"
    inv = {v: p for p, v in truth.items()}
    L = [f"Fix {base} in seat 0 and number the seats 0 to {n - 1} going to each person's right; 'immediately to the right' means one seat number higher (after {n - 1} comes 0)."] + r[1]
    L.append(f"Going to the right from {base}: " + ", ".join(inv[i] for i in range(n)) + ".")
    a, b = random.sample(P, 2)
    if random.random() < .25:
        m = (truth[b] - truth[a]) % n - 1
        return row("seating", "integer", q + f"Counting from {a} towards {a}'s right, how many people sit between {a} and {b}?",
                   L + [f"{a} is in seat {truth[a]} and {b} in seat {truth[b]}: ({truth[b]} - {truth[a]}) mod {n} - 1 = {m}."], m, diff=4)
    if even and random.random() < .25:
        s = (truth[a] + n // 2) % n
        return row("seating", "name", q + f"Who sits directly opposite {a}?", L + [f"{a} is in seat {truth[a]}; the opposite seat is {s}: {inv[s]}."], inv[s], diff=4)
    d, e = rint(1, 3), pick(["left", "right"])
    s = (truth[a] + (d if e == "right" else -d)) % n
    w = "immediately" if d == 1 else ORD[d]
    return row("seating", "name", q + f"Who sits {w} to the {e} of {a}?", L + [f"{a} is in seat {truth[a]}, so the required seat is {s}: {inv[s]}."], inv[s], diff=4)


# ---------------------------------------------------------------- scheduling (several attributes per day)
ATTR = [("role", ["Analyst", "Architect", "Engineer", "Tester", "Writer", "Manager", "Designer", "Accountant"], "the {} interview", "interviews for the {} role"),
        ("city", ["Pune", "Delhi", "Mumbai", "Chennai", "Jaipur", "Kochi", "Nagpur", "Bhopal"], "the interview in {}", "has the interview in {}")]
THEMES = [("interview", ATTR),
          ("talk", [("topic", ["Robotics", "Genetics", "Climate", "Finance", "History", "Music", "Energy"], "the {} talk", "gives the {} talk"),
                    ("hall", ["Red", "Blue", "Green", "Amber", "Violet", "White", "Silver"], "the talk in the {} hall", "speaks in the {} hall")]),
          ("exam", [("subject", ["Physics", "Hindi", "Biology", "English", "Civics", "Geography", "Chemistry"], "the {} exam", "writes the {} exam"),
                    ("centre", ["Agra", "Surat", "Indore", "Mysuru", "Patna", "Ranchi", "Shimla"], "the exam in {}", "writes the exam in {}")])]


def scheduling():
    n = pick([5, 6, 6])
    D = DAYS[:n]
    P = names(n)
    ev, attrs = pick(THEMES)
    attrs = attrs if random.random() < .75 else attrs[:1]
    kinds = [("person", P, "{}'s " + ev, None)]
    for a in attrs:
        kinds.append((a[0], random.sample(a[1], n), a[2], a[3]))
    truth = {}
    for k, vals, *_ in kinds:
        for d, v in enumerate(random.sample(vals, n)):
            truth[(k, v)] = d
    fmt = {k: f for k, _, f, _ in kinds}
    verb = {k: v for k, _, _, v in kinds}
    items = list(truth)
    lab = lambda x: fmt[x[0]].format(x[1])
    cap = lambda s: s[0].upper() + s[1:]

    def clue():
        a, b = random.sample(items, 2)
        A, B = truth[a], truth[b]
        if a[0] == "person" and b[0] != "person" and A == B and random.random() < .9:
            return (a, b, lambda x, y: x == y, f"{a[1]} {verb[b[0]].format(b[1])}")
        if a[0] != b[0] and "person" not in (a[0], b[0]) and A == B:
            return (a, b, lambda x, y: x == y, f"{cap(lab(a))} is on the same day as {lab(b)}")
        k = rint(0, 6)
        if k == 0 and random.random() < .5:
            return (a, None, lambda x, A=A: x == A, f"{cap(lab(a))} is on {D[A]}")
        if k in (1, 2) and B - A == 1:
            return (a, b, lambda x, y: y - x == 1, pick([f"{cap(lab(a))} is on the day immediately before {lab(b)}", f"{cap(lab(b))} is on the day immediately after {lab(a)}"]))
        if k == 3 and abs(A - B) == 1:
            return (a, b, lambda x, y: abs(x - y) == 1, f"{cap(lab(a))} and {lab(b)} are on consecutive days")
        if k == 4 and A < B:
            return (a, b, lambda x, y: x < y, f"{cap(lab(a))} is on an earlier day than {lab(b)}")
        if k == 5 and random.random() < .4:
            z = rint(0, n - 1)
            if z != A:
                return (a, None, lambda x, z=z: x != z, f"{cap(lab(a))} is not on {D[z]}")
        if k == 6 and abs(A - B) == 2:
            return (a, b, lambda x, y: abs(x - y) == 2, f"There is exactly one day between {lab(a)} and {lab(b)}")
        return None

    def dstr(x, dom):
        s = sorted(dom)
        if len(s) == 1:
            return f"is on {D[s[0]]}"
        if len(s) <= 3:
            return f"can only be on {join([D[i] for i in s], 'or')}"
        return f"is not on {join([D[i] for i in range(n) if i not in s], 'or')}" if len(s) < n else "can be on any day"

    def solve(cl):
        dom = {x: set(range(n)) for x in items}
        L = []
        order = sorted(range(len(cl)), key=lambda i: cl[i][1] is not None)
        while any(len(d) > 1 for d in dom.values()):
            best = None
            for i in order:
                a, b, f, _ = cl[i]
                if b is None:
                    na = {x for x in dom[a] if f(x)}
                    if na != dom[a]:
                        best = (0, i, na, None)
                        break
                    continue
                na = {x for x in dom[a] if any(f(x, y) for y in dom[b])}
                nb = {y for y in dom[b] if any(f(x, y) for x in dom[a])}
                g = len(dom[a]) - len(na) + len(dom[b]) - len(nb)
                if g:
                    sc = -g - 10 * ((len(na) == 1 < len(dom[a])) + (len(nb) == 1 < len(dom[b])))
                    if best is None or sc < best[0]:
                        best = (sc, i, na, nb)
            if best:
                _, i, na, nb = best
                a, b, f, _ = cl[i]
                ch = []
                pre = ""
                if b is not None:
                    known = [x for x in (a, b) if len(dom[x]) < n]
                    if known:
                        pre = " and ".join(f"{lab(x)} {dstr(x, dom[x])}" for x in known) + ", so "
                for x, nd in ((a, na), (b, nb)):
                    if x is not None and nd != dom[x]:
                        ch.append((x, nd))
                L.append("- " + cap(f"{pre}by clue {i + 1}, " + " and ".join(f"{lab(x)} {dstr(x, nd)}" for x, nd in ch) + "."))
                for x, nd in ch:
                    dom[x] = nd
            else:
                hit = None
                for k, vals, *_ in kinds:
                    for d in range(n):
                        c = [v for v in vals if d in dom[(k, v)]]
                        if len(c) == 1 and len(dom[(k, c[0])]) > 1:
                            hit = (k, c[0], d)
                            break
                    if hit:
                        break
                if not hit:
                    return None
                k, v, d = hit
                L.append(f"- Only {lab((k, v))} can still be on {D[d]}, so it is on {D[d]}.")
                dom[(k, v)] = {d}
            chg = True
            while chg:
                chg = False
                for k, vals, *_ in kinds:
                    for v in vals:
                        if len(dom[(k, v)]) == 1:
                            d = next(iter(dom[(k, v)]))
                            for w in vals:
                                if w != v and d in dom[(k, w)]:
                                    dom[(k, w)] = dom[(k, w)] - {d}
                                    chg = True
                                    if len(dom[(k, w)]) == 1:
                                        L.append(f"- The only day left for {lab((k, w))} is {D[next(iter(dom[(k, w)]))]}.")
        return dom, L

    cl, seen = [], set()
    for _ in range(150):
        c = clue()
        if c and c[3] not in seen and not any({c[0], c[1]} == {d[0], d[1]} for d in cl):
            seen.add(c[3])
            cl.append(c)
            if len(cl) > 4 and solve(cl):
                break
    else:
        return None
    for c in list(cl):
        r = [d for d in cl if d is not c]
        if solve(r):
            cl = r
    if len(cl) > 14:
        return None
    random.shuffle(cl)
    dom, L = solve(cl)
    assert all(dom[x] == {truth[x]} for x in items)
    q = pick([f"{NUM[n].capitalize()} people, {join(P)}, each have one {ev} this week, on {NUM[n]} different days from Monday to {D[-1]} (one per day).",
              f"From Monday to {D[-1]}, exactly one {ev} takes place each day, for {join(P)} in some order."])
    for a in kinds[1:]:
        q += f" Each has a different {a[0]}: {join(sorted(a[1]))}."
    q += "\nClues:\n" + "\n".join(f"{i}. {c[3]}." for i, c in enumerate(cl, 1)) + "\n"
    L = ["Track the possible days of each item; once an item's day is fixed, no other item of the same kind can use that day."] + L
    a = pick(items)
    if random.random() < .34:
        return row("scheduling", "day", q + f"On which day is {lab(a)}?", L + [f"So {lab(a)} is on {D[truth[a]]}."], D[truth[a]], diff=4)
    k, vals, *_ = pick(kinds)
    if k == a[0]:
        return None
    v = next(v for v in vals if truth[(k, v)] == truth[a])
    what = "Who has the event on the same day as" if k == "person" else f"Which {k} goes with"
    return row("scheduling", "name" if k == "person" else "word", q + f"{what} {lab(a)}?",
               L + [f"{cap(lab(a))} is on {D[truth[a]]}, and {lab((k, v))} is on {D[truth[a]]}."], v, diff=4)


# ---------------------------------------------------------------- blood relations
G = {"parent": ("father", "mother"), "child": ("son", "daughter"), "sib": ("brother", "sister"), "spouse": ("husband", "wife"),
     "gp": ("grandfather", "grandmother"), "gc": ("grandson", "granddaughter"), "ua": ("uncle", "aunt"), "nn": ("nephew", "niece"),
     "cousin": ("cousin", "cousin"), "pil": ("father-in-law", "mother-in-law"), "cil": ("son-in-law", "daughter-in-law"), "sil": ("brother-in-law", "sister-in-law")}
COMP = {("self", x): x for x in ("parent", "child", "sib", "spouse")}
COMP.update({("parent", "parent"): "gp", ("parent", "sib"): "ua", ("parent", "spouse"): "parent", ("spouse", "parent"): "pil", ("spouse", "child"): "child",
             ("spouse", "sib"): "sil", ("child", "sib"): "child", ("child", "spouse"): "cil", ("child", "child"): "gc", ("sib", "parent"): "parent",
             ("sib", "child"): "nn", ("sib", "spouse"): "sil", ("gp", "spouse"): "gp", ("gc", "sib"): "gc", ("ua", "child"): "cousin", ("ua", "spouse"): "ua",
             ("nn", "sib"): "nn", ("cousin", "sib"): "cousin", ("pil", "spouse"): "pil", ("cil", "spouse"): "child", ("cil", "child"): "gc", ("cousin", "parent"): "ua"})
INV = {"parent": "child", "child": "parent", "sib": "sib", "spouse": "spouse", "gp": "gc", "gc": "gp", "ua": "nn", "nn": "ua", "cousin": "cousin", "pil": "cil", "cil": "pil", "sil": "sil"}
FACT = "Assume every marriage is between a man and a woman, nobody has married more than once, there are no step- or half-relations, and there are no family links other than those implied by the statements."
CH = "Choose one word from: father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, aunt, nephew, niece, husband, wife, cousin, father-in-law, mother-in-law, son-in-law, daughter-in-law, brother-in-law, sister-in-law."


def _chain(L):
    """Random walk: list of (step, sex), with the running relation."""
    for _ in range(200):
        sx = rint(0, 1)
        rel, cur, out = "self", sx, []
        for i in range(L):
            opts = [s for (r, s) in COMP if r == rel and not (out and {out[-1][0], s} == {"spouse"})
                    and not (out and out[-1][0] == "spouse" and s == "spouse")]
            if out and out[-1][0] == "cousin":
                opts = []
            if not opts:
                break
            s = pick(opts)
            if s == "spouse":
                g = 1 - cur
            else:
                g = rint(0, 1)
            nr = COMP[(rel, s)]
            if rel == "cousin" and s == "parent":
                break          # which uncle/aunt is unclear for in-laws; keep it simple
            out.append((s, g, nr))
            rel, cur = nr, g
        if len(out) == L:
            return sx, out
    return None


def blood():
    L = pick([3, 4, 4, 5, 5, 6])
    c = _chain(L)
    if not c:
        return None
    sx, ch = c
    if random.random() < .5:
        S = pick([MALE, FEMALE][sx:sx + 1][0])
        w = [G[s][g] for s, g, _ in ch]
        g = ch[-1][1]
        who = ["man", "woman"][g]
        said = "my " + "'s ".join(w) if random.random() < .6 or L > 4 else "the " + " of the ".join(reversed(w[1:])) + f" of my {w[0]}"
        he = ["He", "She"][g]
        q = pick([f"Pointing to a {who} in a photograph, {S} said, \"{he} is {said}.\"", f"{S} introduced a {who} to a colleague with the words, \"{he} is {said}.\"",
                  f"Looking at a portrait of a {who}, {S} remarked, \"{he} is {said}.\""]) + " " + FACT
        steps = [f"\"my\" refers to {S}, who is {['male', 'female'][sx]}. Build the relation outwards from {S}."]
        prev = f"{S}"
        for i, (s, gg, r) in enumerate(ch):
            lab = f"{S}'s {G[r][gg]}"
            if i:
                steps.append(f"The {G[s][gg]} of {prev} is {lab}.")
            prev = lab
        R = G[ch[-1][2]][g]
        if random.random() < .65:
            return row("blood", "word", q + f" How is the {who} related to {S}? Complete the sentence \"The {who} is {S}'s ____.\" {CH}", steps + [f"So the {who} is {S}'s {R}."], R, diff=4)
        I = G[INV[ch[-1][2]]][sx]
        return row("blood", "word", q + f" How is {S} related to the {who}? Complete the sentence \"{S} is the ____ of the {who}.\" {CH}",
                   steps + [f"So the {who} is {S}'s {R}. {S} is {['male', 'female'][sx]}, so {S} is the {I} of the {who}."], I, diff=4)
    P, used = [], set()
    for g in [sx] + [x[1] for x in ch]:
        P.append(pick([x for x in (MALE, FEMALE)[g] if x not in used]))
        used.add(P[-1])
    sex = [sx] + [x[1] for x in ch]
    st = []
    for i, (s, g, _) in enumerate(ch):
        a, b = P[i], P[i + 1]
        if random.random() < .6:
            st.append(f"{b} is {a}'s {G[s][g]}.")
        else:
            st.append(f"{a} is the {G[INV[s]][sex[i]]} of {b}.")
    said = " ".join(st)
    extra = []
    for i in (0, L):
        extra.append(f"{P[i]} is {['male', 'female'][sex[i]]}.")
    if random.random() < .5:
        x = pick([y for y in ALL if y not in used])
        i = rint(0, L)
        extra.append(f"{P[i]} is {x}'s {('father', 'mother')[sex[i]]}.") if not any(s in ("child",) for s, *_ in ch) and i in (0,) and ch[0][0] != "sib" else None
    allst = st + [e for e in extra if e]
    random.shuffle(allst)
    q = pick(["In a family, the following is known. ", "Consider these facts about a joint family. ", ""]) + " ".join(allst) + " " + FACT
    steps = ["Chain of links: " + " - ".join(P) + "."]
    for i, (s, g, r) in enumerate(ch):
        if i == 0:
            steps.append(f"{P[1]} is {P[0]}'s {G[r][g]}.")
        else:
            steps.append(f"{P[i + 1]} is {P[i]}'s {G[s][g]} and {P[i]} is {P[0]}'s {G[ch[i - 1][2]][sex[i]]}, so {P[i + 1]} is {P[0]}'s {G[r][g]}.")
    R = G[ch[-1][2]][sex[-1]]
    if random.random() < .5:
        return row("blood", "word", q + f" How is {P[-1]} related to {P[0]}? Complete the sentence \"{P[-1]} is {P[0]}'s ____.\" {CH}", steps, R, diff=4)
    I = G[INV[ch[-1][2]]][sx]
    return row("blood", "word", q + f" How is {P[0]} related to {P[-1]}? Complete the sentence \"{P[0]} is {P[-1]}'s ____.\" {CH}",
               steps + [f"{P[0]} is {['male', 'female'][sx]}, so {P[0]} is {P[-1]}'s {I}."], I, diff=4)


# ---------------------------------------------------------------- directions
CMP = ["North", "East", "South", "West"]
VEC = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def dirname(x, y):
    a = "North" if y > 0 else "South" if y < 0 else ""
    b = "East" if x > 0 else "West" if x < 0 else ""
    return "-".join(z for z in (a, b) if z)


def _walk(name, n, start=(0, 0), U="km"):
    f = rint(0, 3)
    x, y = start
    d = rint(1, 15)
    x, y = x + VEC[f][0] * d, y + VEC[f][1] * d
    t = [f"{name} walks {d} {U} towards the {CMP[f]}."]
    s = [f"Walk {d} {U} {CMP[f]}: position ({x}, {y})."]
    for _ in range(n - 1):
        k = pick(["left", "right", "left", "right", "back"])
        f = (f + {"left": -1, "right": 1, "back": 2}[k]) % 4
        d = rint(1, 15)
        x, y = x + VEC[f][0] * d, y + VEC[f][1] * d
        turn = {"left": pick(["turns left", "takes a left turn"]), "right": pick(["turns right", "takes a right turn"]), "back": "turns around to face the opposite direction"}[k]
        t.append(f"{pick(['Then', 'Next,', 'After that'])} {name} {turn} and walks {d} {U}.")
        s.append(f"{'Turn ' + k if k != 'back' else 'Turn around'}, now facing {CMP[f]}; walk {d} {U}: position ({x}, {y}).")
    return " ".join(t), s, (x, y), f


def direction():
    U = pick(["km", "km", "m"])
    two = random.random() < .35
    a, b = names(2)
    place = pick(["home", "the school gate", "the bus stop", "the temple", "the library"])
    t, s, (x, y), f = _walk(a, rint(3, 4) if two else rint(5, 8), U=U)
    ax = f"Place {place} at (0, 0) with North as +y and East as +x."
    if two:
        t2, s2, (x2, y2), _ = _walk(b, rint(3, 4), U=U)
        q = f"{a} and {b} both start from {place}. {t} {t2}"
        dx, dy = x2 - x, y2 - y
        S = [ax, f"{a}:"] + s + [f"{b}:"] + s2 + [f"{b}'s position relative to {a}: ({x2} - {x}, {y2} - {y}) = ({dx}, {dy}).".replace("- -", "+ ")]
        A, B, rel = b, a, f"{a}'s position"
    else:
        q = f"{a} starts from {place}. {t}"
        dx, dy = x, y
        S = [ax] + s
        A, B, rel = a, place, place
    if (dx, dy) == (0, 0):
        return None
    k = rint(0, 3)
    if k == 0 and not two:
        return row("direction", "direction", q + f" Which direction is {a} facing at the end?", S + [f"The final facing direction is {CMP[f]}."], CMP[f], diff=4)
    r = math.isqrt(dx * dx + dy * dy)
    if r * r == dx * dx + dy * dy:
        return row("direction", "integer", q + f" What is the shortest distance (in {U}) between {'the two of them' if two else a + ' and ' + place} at the end?",
                   S + [f"Distance = sqrt({abs(dx)}^2 + {abs(dy)}^2) = sqrt({dx * dx + dy * dy}) = {r}."], r, diff=4)
    if random.random() < .3:
        m = abs(dx) + abs(dy)
        v = round(math.hypot(dx, dy) + 1e-9, 2)
        return row("direction", "decimal", q + f" What is the straight-line distance (in {U}) between {'the two of them' if two else a + ' and ' + place} at the end?",
                   S + [f"Distance = sqrt({abs(dx)}^2 + {abs(dy)}^2) = sqrt({dx * dx + dy * dy}) = {v:g}."], f"{v:g}", diff=4)
    d = dirname(dx, dy)
    return row("direction", "direction", q + f" At the end, in which direction is {A} from {B}?", S + [f"The offset ({dx}, {dy}) points {d}."], d, diff=4)


# ---------------------------------------------------------------- coding
WORDS = "BRAVE LEMON MARKET TRAIN FOREST PLANET WINDOW SILVER GARDEN ORANGE BRIDGE CASTLE DOCTOR ENGINE FLOWER GUITAR HAMMER ISLAND JUNGLE KETTLE LADDER MIRROR NEEDLE OFFICE PENCIL QUARTZ RABBIT SADDLE TEMPLE VIOLIN WALNUT YELLOW ZEBRA ANCHOR BASKET CAMERA DRAGON ELEVEN FATHER GOLDEN HARBOR INSECT JACKET LAPTOP MONKEY NATURE OYSTER PARROT ROCKET SUMMER TURTLE UMBRELLA VILLAGE WEATHER BLANKET CAPTAIN DIAMOND FARMER HOLIDAY KITCHEN LIBRARY MACHINE NETWORK PICTURE STATION THUNDER".split()
C2 = lambda i: chr(65 + i % 26)


def _rule():
    parts = []
    if random.random() < .45:
        parts.append(("rev",))
    if random.random() < .35:
        parts.append(("atb",))
    k = rint(0, 3)
    if k == 0:
        parts.append(("shift", [pick([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7])], "each letter is moved the same number of places"))
    elif k == 1:
        a, b = random.sample([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], 2)
        parts.append(("shift", [a, b], "two shifts alternate"))
    elif k == 2:
        s, d = pick([1, 2, 3, -1, -2]), pick([1, -1, 2])
        parts.append(("shift", [s + d * i for i in range(12)], "the shift changes by a fixed step"))
    else:
        parts.append(("shift", random.sample([-3, -2, -1, 1, 2, 3, 4], 3), "three shifts repeat"))
    return parts


def _apply(w, rule, inv=False):
    L = []
    for p in (reversed(rule) if inv else rule):
        o = w
        if p[0] == "rev":
            w = w[::-1]
            L.append(f"Reverse {o}: {w}.")
        elif p[0] == "atb":
            w = "".join(chr(155 - ord(c)) for c in w)
            L.append(f"Take opposite letters (A<->Z) of {o}: {w}.")
        else:
            sh = [p[1][i % len(p[1])] * (-1 if inv else 1) for i in range(len(w))]
            n = "".join(C2(ord(c) - 65 + s) for c, s in zip(w, sh))
            L.append(f"{'Undo the shifts on' if inv else 'Shift'} {o}: " + ", ".join(f"{c}{s:+d}={d}" for c, s, d in zip(w, sh, n)) + f", giving {n}.")
            w = n
    return w, L


def coding():
    rule = _rule()
    a, b, c = random.sample([w for w in WORDS if len(w) >= 5], 3)
    A, sa = _apply(a, rule)
    B, _ = _apply(b, rule)
    Cc, sc = _apply(c, rule)
    q = pick(["In a certain code language, every word is coded by applying the same rule to its letters.", "A spy encodes words with one fixed letter rule.",
              "In a code, words are disguised by always following the same rule."]) + " Letters wrap around (after Z comes A). " + f"{a} is written as {A} and {b} is written as {B}. "
    S = [f"Work out the rule from {a} -> {A}."]
    t = a
    for p in rule[:-1]:
        o = t
        t = t[::-1] if p[0] == "rev" else "".join(chr(155 - ord(x)) for x in t)
        S.append(f"{'Write it backwards' if p[0] == 'rev' else 'Take opposite letters (A<->Z, B<->Y)'}: {o} becomes {t}.")
    sh = rule[-1]
    d = [sh[1][i % len(sh[1])] for i in range(len(t))]
    S.append(f"Compare {t} with {A}: " + ", ".join(f"{x}->{y} ({s:+d})" for x, y, s in zip(t, A, d)) + f". So {sh[2]}.")
    S.append(f"The same steps turn {b} into {B}, as given.")
    if random.random() < .65:
        return row("coding", "sequence", q + f"How is {c} written in this code?", S + [f"Apply it to {c}:"] + sc, Cc, diff=4)
    w, si = _apply(Cc, rule, True)
    assert w == c
    return row("coding", "word", q + f"Which word is written as {Cc}?", S + [f"Undo the steps in reverse order for {Cc}:"] + si, c, "Answer with just the word in capital letters.", 4)


# ---------------------------------------------------------------- series
def series():
    n = rint(6, 8)
    k = rint(0, 9)
    if k == 0:                                    # second differences
        a, d, dd = rint(1, 20), rint(1, 9), rint(1, 6)
        t = [a]
        ds = [d + dd * i for i in range(n)]
        for x in ds:
            t.append(t[-1] + x)
        S = ["Differences: " + ", ".join(f"{x:+d}" for x in ds[:n - 1]) + ".", f"The differences rise by {dd} each time, so the next difference is {ds[n - 1]:+d}.", f"Next term: {t[n - 1]} + {ds[n - 1]} = {t[n]}."]
    elif k == 1:                                  # x*m+c
        m, c, a = pick([2, 3, 4]), pick([-3, -2, -1, 1, 2, 3, 5]), rint(2, 7)
        n = 6
        t = [a]
        for _ in range(n):
            t.append(t[-1] * m + c)
        S = [f"Rule: multiply by {m}, then add {c}." , f"Check: {t[0]} x {m} {'+' if c > 0 else '-'} {abs(c)} = {t[1]}; {t[1]} x {m} {'+' if c > 0 else '-'} {abs(c)} = {t[2]}.", f"Next term: {t[n - 1]} x {m} {'+' if c > 0 else '-'} {abs(c)} = {t[n]}."]
    elif k == 2:                                  # interleaved
        a, b, d, e = rint(1, 30), rint(20, 70), rint(2, 9), pick([-7, -5, -4, -3, 3, 5, 6, 8])
        n = 8
        t = [a + d * (i // 2) if i % 2 == 0 else b + e * (i // 2) for i in range(n + 1)]
        S = ["Two series are interleaved.", "Odd positions: " + ", ".join(map(str, t[:n:2])) + f" (change {d:+d}).", "Even positions: " + ", ".join(map(str, t[1:n:2])) + f" (change {e:+d}).",
             f"The next term is in an odd position: {t[n - 2]} {d:+d} = {t[n]}."]
    elif k == 3:                                  # fibonacci-like
        t = [rint(1, 9), rint(1, 12)]
        c = pick([0, 0, 1, 2])
        while len(t) <= n:
            t.append(t[-1] + t[-2] + c)
        x = f" plus {c}" if c else ""
        y = f" + {c}" if c else ""
        S = [f"Each term is the sum of the previous two{x}.", f"Check: {t[0]} + {t[1]}{y} = {t[2]}; {t[1]} + {t[2]}{y} = {t[3]}.", f"Next term: {t[n - 2]} + {t[n - 1]}{y} = {t[n]}."]
    elif k == 4:                                  # squares/cubes offset
        p, c, s = pick([2, 2, 3]), pick([-3, -2, -1, 1, 2, 3, 4]), rint(2, 6)
        t = [(s + i) ** p + c for i in range(n + 1)]
        S = [f"Compare with {'squares' if p == 2 else 'cubes'}: " + ", ".join(f"{t[i]} = {s + i}^{p} {'+' if c > 0 else '-'} {abs(c)}" for i in range(4)) + ".", f"Next term: {s + n}^{p} {'+' if c > 0 else '-'} {abs(c)} = {t[n]}."]
    elif k == 5:                                  # multiply by growing factor
        a, s = rint(1, 5), pick([1, 2])
        n = 6
        t = [a]
        for i in range(n):
            t.append(t[-1] * (s + i))
        S = [f"Ratios: " + ", ".join(f"x{s + i}" for i in range(n - 1)) + ".", f"Next term: {t[n - 1]} x {s + n - 1} = {t[n]}."]
    elif k == 6:                                  # third-order
        a, d, dd, e = rint(1, 10), rint(1, 5), rint(1, 4), rint(1, 3)
        n = 7
        dds = [dd + e * i for i in range(n)]
        ds = [d]
        for x in dds:
            ds.append(ds[-1] + x)
        t = [a]
        for x in ds[:n]:
            t.append(t[-1] + x)
        S = ["Differences: " + ", ".join(map(str, ds[:n - 1])) + ".", "Differences of these: " + ", ".join(map(str, dds[:n - 2])) + f", which rise by {e}.",
             f"Next second difference: {dds[n - 2]}; next difference: {ds[n - 2]} + {dds[n - 2]} = {ds[n - 1]}.", f"Next term: {t[n - 1]} + {ds[n - 1]} = {t[n]}."]
    elif k == 7:                                  # n(n+1) or n^2+n+c, primes
        P = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
        s, m, c = rint(0, 6), pick([1, 1, 2, 3]), pick([0, 0, 1, -1])
        n = 6
        t = [P[s + i] * m + c for i in range(n + 1)]
        how = (f" times {m}" if m > 1 else "") + (f" {'plus' if c > 0 else 'minus'} {abs(c)}" if c else "")
        S = [f"The terms are consecutive primes{how}: " + ", ".join(str(P[s + i]) for i in range(n)) + ".", f"The next prime is {P[s + n]}, so the next term is {t[n]}."]
    elif k == 8:                                  # alternating ops
        a, m, c = rint(2, 9), pick([2, 3]), pick([-4, -3, -1, 1, 2, 3, 5])
        n = 7
        t = [a]
        for i in range(n):
            t.append(t[-1] * m if i % 2 == 0 else t[-1] + c)
        w = f"x {m}" if (n - 1) % 2 == 0 else f"{c:+d}"
        S = [f"Two operations alternate: x {m}, then {c:+d}.", f"Check: {t[0]} x {m} = {t[1]}; {t[1]} {c:+d} = {t[2]}; {t[2]} x {m} = {t[3]}.", f"Next step is {w}: {t[n - 1]} {w} = {t[n]}."]
    else:                                         # letter groups
        n = 5
        m = pick([2, 3, 4])
        a = [rint(0, 25) for _ in range(m)]
        d = [pick([-4, -3, -2, -1, 1, 2, 3, 4, 5]) for _ in range(m)]
        t = ["".join(C2(a[j] + d[j] * i) for j in range(m)) for i in range(n + 1)]
        S = ["Treat each letter position as its own series (A=1, ..., Z=26, wrapping around)."]
        for j in range(m):
            S.append(f"{ORD[j + 1].capitalize()} letters: " + ", ".join(x[j] for x in t[:n]) + f" (shift {d[j]:+d}), next {t[n][j]}.")
        S.append(f"Next group: {t[n]}.")
        return row("series", "sequence", pick(["What comes next in the series ", "Find the next group: ", "Continue the letter pattern: "]) + ", ".join(t[:n]) + ", ?", S, t[n], diff=4)
    if max(abs(x) for x in t) > 200000:
        return None
    if random.random() < .15 and n >= 7 and k in (0, 4, 3):
        i = rint(2, n - 1)
        w = t[i] + pick([-3, -2, -1, 1, 2, 3])
        seq = t[:n]
        good = seq[i]
        seq[i] = w
        if w in t:
            return None
        rule = {0: f"the differences rise by {dd if k == 0 else 0} each time", 4: "the terms follow n^p + c", 3: "each term is the sum of the previous two" + (f" plus {c}" if k == 3 and c else "")}[k]
        if k == 4:
            rule = f"the terms are consecutive {'squares' if p == 2 else 'cubes'} {'plus' if c > 0 else 'minus'} {abs(c)}"
        return row("series", "integer", "One number in this series is wrong: " + ", ".join(map(str, seq)) + ". Which number is wrong?",
                   [f"Rule (it fits all terms except one): {rule}.", "Correct series: " + ", ".join(map(str, t[:n])) + ".", f"The {nth(i + 1)} term should be {good}, but {w} is shown."], w, diff=4)
    return row("series", "integer", pick(["What comes next in the series ", "Find the next number: ", "Continue the pattern: ", "Which number should replace the question mark: "]) + ", ".join(map(str, t[:n])) + ", ?", S, t[n], diff=4)


# ---------------------------------------------------------------- calendar and clocks
MON = "January February March April May June July August September October November December".split()


def calendar():
    k = rint(0, 5)
    if k == 0:
        d0 = datetime.date(rint(1950, 2080), rint(1, 12), rint(1, 28))
        g = rint(40, 420)
        s = pick([1, -1])
        w = DAYS[d0.weekday()]
        r = g % 7
        a = DAYS[(d0.weekday() + s * r) % 7]
        dt = lambda d: f"{d.day} {MON[d.month - 1]} {d.year}"
        return row("calendar", "day", f"{dt(d0)} is a {w}. What day of the week is it {g} days {'after' if s > 0 else 'before'} that date?",
                   [f"{g} = 7 x {g // 7} + {r}, so move {r} day{'s' if r != 1 else ''} {'forward' if s > 0 else 'back'} from {w}.", f"That gives {a}."], a, diff=4)
    if k == 1:
        H, m = rint(1, 12), rint(0, 59)
        a = abs(Fraction(60 * (H % 12) - 11 * m, 2))
        b = min(a, 360 - a)
        s = [f"Hour hand: 30 x {H % 12} + {m}/2 = {num(30 * (H % 12) + Fraction(m, 2))} degrees. Minute hand: 6 x {m} = {6 * m} degrees.", f"Difference = {num(a)} degrees."]
        if a > 180:
            s.append(f"This exceeds 180, so the smaller angle is 360 - {num(a)} = {num(b)}.")
        return row("calendar", "decimal", f"At {H}:{m:02d}, what is the smaller angle (in degrees) between the hands of an analogue clock?", s, num(b), diff=4)
    if k == 2:
        t0, r, el = rint(5, 10) * 60, pick([2, 3, 4, 5, 6, 8, 10, 12]), rint(4, 13) * 60 + pick([0, 0, 30])
        g = pick([1, -1])
        if (el * r) % 60:
            return None
        sh = t0 + el + g * el * r // 60
        if sh >= 1440:
            return None
        w = "gains" if g > 0 else "loses"
        if random.random() < .5:
            return row("calendar", "time", f"A clock that {w} {r} minutes every hour is set right at {hm(t0)}. What time does it show when the correct time is {hm(t0 + el)} the same day?",
                       [f"Elapsed: {el} minutes = {num(Fraction(el, 60))} hours.", f"Total error = {num(Fraction(el, 60))} x {r} = {el * r // 60} minutes {'fast' if g > 0 else 'slow'}.", f"Clock shows {hm(t0 + el)} {'+' if g > 0 else '-'} {el * r // 60} minutes = {hm(sh)}."], hm(sh), diff=4)
        c = sh - t0
        return row("calendar", "time", f"A clock that {w} {r} minutes every hour is set right at {hm(t0)}. Later the same day it shows {hm(sh)}. What is the correct time then?",
                   [f"The clock has moved {c} minutes.", f"In 60 correct minutes it moves {60 + g * r} minutes, so the correct elapsed time = {c} x 60/{60 + g * r} = {el} minutes.", f"Correct time = {hm(t0)} + {el // 60} hours {el % 60} minutes = {hm(t0 + el)}."], hm(t0 + el), diff=4)
    if k == 3:
        y, mo = rint(1990, 2060), rint(1, 12)
        n = (datetime.date(y + mo // 12, mo % 12 + 1, 1) - datetime.date(y, mo, 1)).days
        f = datetime.date(y, mo, 1).weekday()
        x, t, o = rint(1, n), rint(0, 6), rint(1, 4)
        w = DAYS[(f + x - 1) % 7]
        first = (t - f) % 7 + 1
        a = first + 7 * (o - 1)
        return row("calendar", "integer", f"In a {n}-day month, the {nth(x)} is a {w}. On what date does the {ORD[o]} {DAYS[t]} fall?",
                   [f"From the {nth(x)} back to the 1st is {x - 1} days = {(x - 1) // 7} weeks + {(x - 1) % 7} days, so the 1st is a {DAYS[f]}.", f"The first {DAYS[t]} is {first - 1} days after the 1st: date {first}.", f"The {ORD[o]} {DAYS[t]}: {first} + {7 * (o - 1)} = {a}."], a, diff=4)
    if k == 4:
        t, legs = rint(4, 20) * 60 + rint(0, 11) * 5, []
        T, s, q = t, [], []
        for w in random.sample(["a bus ride of", "a waiting time of", "a train journey of", "a walk of", "a taxi ride of"], 3):
            d = rint(2, 40) * 5
            s.append(f"{hm(T)} + {d // 60} h {d % 60} min = {hm(T + d)}.")
            T += d
            q.append(f"{w} {d // 60} hours {d % 60} minutes" if d >= 60 else f"{w} {d} minutes")
        n = names(1)[0]
        if random.random() < .5:
            return row("calendar", "time", f"{n} leaves home at {hm(t)}. The trip consists of {q[0]}, {q[1]} and {q[2]}. At what time does {n} arrive?", s, hm(T), diff=4)
        s, U = [], T
        for i in (2, 1, 0):
            pass
        tot = T - t
        return row("calendar", "time", f"{n} must arrive at {hm(T)}. The trip consists of {q[0]}, {q[1]} and {q[2]}. At what time must {n} leave?",
                   [f"Total travel time = {tot} minutes = {tot // 60} hours {tot % 60} minutes.", f"{hm(T)} minus {tot // 60} hours {tot % 60} minutes = {hm(t)}."], hm(t), diff=4)
    o = rint(1, 6)
    b = rint(1, 6)
    t = rint(0, 6)
    # "If the day before yesterday was X, what is the day after tomorrow"
    ph = [("the day before yesterday", -2), ("yesterday", -1), ("today", 0), ("tomorrow", 1), ("the day after tomorrow", 2), (f"{o + 2} days ago", -(o + 2)), (f"{b + 2} days from now", b + 2)]
    (p1, x1), (p2, x2) = random.sample(ph, 2)
    td = (t - x1) % 7
    a = DAYS[(td + x2) % 7]
    return row("calendar", "day", f"If {p1} {'was' if x1 < 0 else 'is' if x1 == 0 else 'will be'} a {DAYS[t]}, which day of the week {'was' if x2 < 0 else 'is' if x2 == 0 else 'will be'} {p2}?",
               [f"{p1[0].upper() + p1[1:]} is {DAYS[t]}, so today is {DAYS[td]}.", f"{p2[0].upper() + p2[1:]} is then {a}."], a, diff=4)


# ---------------------------------------------------------------- arithmetic
def arith():
    k = rint(0, 8)
    a, b, c = names(3)
    if k == 0:
        x, y = random.sample([6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 30, 36, 40], 2)
        z = pick([10, 12, 15, 20, 24, 30, 40, 60])
        d = rint(1, 4)
        r = Fraction(1, x) + Fraction(1, y) + Fraction(1, z)
        left = 1 - r * d
        if left <= 0:
            return None
        r2 = Fraction(1, x) + Fraction(1, y)
        t = left / r2 + d
        return row("arith", "decimal", f"{a}, {b} and {c} can finish a job alone in {x}, {y} and {z} days respectively. They start together, but {c} leaves after {d} day{'s' if d > 1 else ''}. How many days does the whole job take in total?",
                   [f"Together per day: 1/{x} + 1/{y} + 1/{z} = {r}.", f"In {d} day{'s' if d > 1 else ''}: {r * d} of the job; remaining {left}.", f"{a} and {b} do 1/{x} + 1/{y} = {r2} per day, so they need {left} / {r2} = {num(left / r2)} days.", f"Total = {d} + {num(left / r2)} = {num(t)}."], num(t), diff=4)
    if k == 1:
        cp, m, d1, d2 = rint(4, 60) * 50, pick([20, 25, 30, 40, 50, 60, 80]), pick([5, 10, 15, 20]), pick([5, 10, 15, 20])
        mp = Fraction(cp * (100 + m), 100)
        s1 = mp * (100 - d1) / 100
        s2 = s1 * (100 - d2) / 100
        p = s2 - cp
        return row("arith", "decimal", f"A trader buys an article for ₹{cp}, marks it {m}% above cost and then gives successive discounts of {d1}% and {d2}%. What is the profit in rupees (negative for a loss)?",
                   [f"Marked price = {cp} x {num(Fraction(100 + m, 100))} = {num(mp)}.", f"After {d1}%: {num(mp)} x {num(Fraction(100 - d1, 100))} = {num(s1)}.", f"After {d2}%: {num(s1)} x {num(Fraction(100 - d2, 100))} = {num(s2)}.", f"Profit = {num(s2)} - {cp} = {num(p)}."], num(p), diff=4)
    if k == 2:
        P, r, n = rint(2, 80) * 500, pick([4, 5, 8, 10, 12, 15, 20]), pick([2, 3])
        A, s = Fraction(P), []
        for i in range(n):
            B = A * (100 + r) / 100
            s.append(f"After year {i + 1}: {num(A)} x {num(Fraction(100 + r, 100))} = {num(B)}.")
            A = B
        si = Fraction(P * r * n, 100)
        ci = A - P
        return row("arith", "decimal", f"By how many rupees does the compound interest (compounded yearly) on ₹{P} for {n} years at {r}% per annum exceed the simple interest?",
                   s + [f"CI = {num(A)} - {P} = {num(ci)}.", f"SI = {P} x {r} x {n} / 100 = {num(si)}.", f"Difference = {num(ci - si)}."], num(ci - si), diff=4)
    if k == 3:
        n, av, n2, av2 = rint(5, 30), rint(20, 60), rint(2, 6), rint(20, 80)
        t = Fraction(n * av + n2 * av2, n + n2)
        return row("arith", "decimal", f"The average marks of {n} students is {av}. {n2} more students, whose average is {av2}, join the group. What is the new average?",
                   [f"Old total = {n} x {av} = {n * av}.", f"New students' total = {n2} x {av2} = {n2 * av2}.", f"New average = {n * av + n2 * av2} / {n + n2} = {num(t)}."], num(t), diff=4)
    if k == 4:
        x, y = rint(2, 60), rint(2, 60)
        if x == y:
            return None
        s, d = x + y, rint(2, 9)
        m = pick([2, 3])
        # a is m times b, d years ago
        yb = rint(3, 20)
        A, B = m * yb + d, yb + d
        k2 = rint(1, 15)
        return row("arith", "integer", f"{d} years ago {a} was {['', '', 'twice', 'three times'][m]} as old as {b}. The sum of their present ages is {A + B}. How old will {a} be {k2} years from now?",
                   [f"Let {b}'s age {d} years ago be x; {a}'s was {m}x.", f"Present sum: {m + 1}x + {2 * d} = {A + B}, so x = {A + B - 2 * d}/{m + 1} = {yb}.", f"{a} is now {m} x {yb} + {d} = {A}.", f"In {k2} years: {A} + {k2} = {A + k2}."], A + k2, diff=4)
    if k == 5:
        o, p = pick([20, 50]), rint(5, 15)
        T = rint(120, 330) if o == 50 else rint(110, 220)
        bl = rint(0, 5)
        sc = rint(int(p * 4), int(p * 8))
        lb = o * 6 - (p * 6 + bl)
        need = T + 1 - sc
        if need <= 0:
            return None
        rr = Fraction(need * 6, lb)
        return row("arith", "decimal", f"A team must beat a total of {T} in a {o}-over match, so it needs {T + 1} to win. After {p}.{bl} overs it has {sc} runs (x.y overs means x complete overs and y balls; an over has 6 balls). What run rate per over does it need from here?",
                   [f"Runs needed = {T + 1} - {sc} = {need}.", f"Balls bowled = 6 x {p} + {bl} = {6 * p + bl}; balls left = {o * 6} - {6 * p + bl} = {lb}.", f"Required rate = {need} x 6 / {lb} = {num(rr)}."], num(rr), diff=4)
    if k == 6:
        P = [a, b, c]
        pay = [rint(1, 20) * 60 for _ in P]
        tot = sum(pay)
        sh = tot // 3
        i = rint(0, 2)
        d = pay[i] - sh
        if d == 0:
            return None
        return row("arith", "integer", f"{a}, {b} and {c} share the cost of a trip equally. {a} paid ₹{pay[0]}, {b} paid ₹{pay[1]} and {c} paid ₹{pay[2]}. How many rupees must {P[i]} {'receive' if d > 0 else 'pay'} to settle up?",
                   [f"Total = {pay[0]} + {pay[1]} + {pay[2]} = {tot}; each share = {tot}/3 = {sh}.", f"{P[i]} paid {pay[i]}, so {P[i]} must {'receive' if d > 0 else 'pay'} {max(pay[i], sh)} - {min(pay[i], sh)} = {abs(d)}."], abs(d), diff=4)
    if k == 7:
        p, q = rint(2, 7), rint(2, 7)
        if math.gcd(p, q) > 1 or p == q:
            return None
        u, ad = rint(3, 12), rint(2, 20)
        r = Fraction(p * u, q * u + ad)
        return row("arith", "integer", f"A mixture contains milk and water in the ratio {p} : {q}. After adding {ad} litres of water the ratio becomes {r.numerator} : {r.denominator}. How many litres of milk are in the mixture?",
                   [f"Let milk = {p}x and water = {q}x.", f"{p}x / ({q}x + {ad}) = {r.numerator}/{r.denominator}, so {p * r.denominator}x = {r.numerator * q}x + {r.numerator * ad}.", f"{p * r.denominator - r.numerator * q}x = {r.numerator * ad}, so x = {u}.", f"Milk = {p} x {u} = {p * u}."], p * u, diff=4)
    u, v = random.sample(range(30, 100, 2), 2)
    h = rint(1, 4)
    D = (u + v) * h + u * 1
    t = Fraction(D - u, u + v)
    return row("arith", "decimal", f"Two towns are {D} km apart. {a} leaves the first town at {u} km/h; one hour later {b} leaves the second town towards {a} at {v} km/h. How many hours after {a} starts do they meet?",
               [f"In the first hour {a} covers {u} km, leaving {D} - {u} = {D - u} km.", f"They close at {u} + {v} = {u + v} km/h, taking {D - u}/{u + v} = {num(t)} hours.", f"Total = 1 + {num(t)} = {num(1 + t)} hours."], num(1 + t), diff=4)


HARD = {"seating": [seating_row, seating_circle], "scheduling": [scheduling], "blood": [blood], "direction": [direction], "coding": [coding],
        "series": [series], "calendar": [calendar], "arith": [arith]}
