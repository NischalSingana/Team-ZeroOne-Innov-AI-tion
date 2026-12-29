"""New puzzle types that are NOT in the public data. Every generator returns a puzzle whose answer is computed
(and, where relevant, checked to be unique) in code, together with a short step-by-step solution."""
import math
from .common import *

YN = "Answer with just the word (yes or no)."


# ================================================================ ordering / positions
def ranking():
    a, b = names(2)
    n = rint(12, 60)
    t = rint(2, n - 1)
    k = rint(0, 4)
    if k == 0:
        return row("ranking", "integer", f"In a class of {n} students, {a} ranks {nth(t)} from the top. What is {a}'s rank from the bottom?",
                   [f"Rank from bottom = total - rank from top + 1 = {n} - {t} + 1 = {n - t + 1}."], n - t + 1)
    if k == 1:
        u = n - t + 1
        return row("ranking", "integer", f"{a} is {nth(t)} from the left end and {nth(u)} from the right end of a queue. How many people are in the queue?",
                   [f"Total = {t} + {u} - 1 = {n}."], n)
    if k == 2:
        x, y = sorted(random.sample(range(1, n + 1), 2))
        r = n - y + 1
        m = y - x - 1
        return row("ranking", "integer", f"In a row of {n} children, {a} is {nth(x)} from the left and {b} is {nth(r)} from the right. How many children stand between them?",
                   [f"{b}'s position from the left = {n} - {r} + 1 = {y}.", f"{a} is at {x}.", f"Between them: {y} - {x} - 1 = {m}."], m)
    if k == 3:
        x, z = rint(2, 20), rint(2, 20)
        y = rint(2, 20)
        # interchange
        if x == y:
            return None
        n = y + rint(3, 20) - 1
        r = n - y + 1
        return row("ranking", "integer", f"{a} is {nth(x)} from the left and {b} is {nth(r)} from the right in a row. When they interchange places, {a} becomes {nth(y)} from the left. How many people are in the row?",
                   [f"After the interchange {a} stands where {b} stood, which is {nth(r)} from the right and {nth(y)} from the left.", f"Total = {y} + {r} - 1 = {n}."], n) if n >= max(x, y) else None
    d = rint(1, 6)
    if t - d < 1:
        return None
    return row("ranking", "integer", f"{a} is {nth(t)} from the top in a class of {n}. {b} is {NUM[d]} rank{'s' if d > 1 else ''} above {a}. What is {b}'s rank from the bottom?",
               [f"{b}'s rank from the top = {t} - {d} = {t - d}.", f"From the bottom: {n} - {t - d} + 1 = {n - t + d + 1}."], n - t + d + 1)


THM = [("tall", "taller", "shorter", "tallest", "shortest"), ("old", "older", "younger", "oldest", "youngest"), ("heavy", "heavier", "lighter", "heaviest", "lightest"),
       ("fast", "faster", "slower", "fastest", "slowest"), ("rich", "richer", "poorer", "richest", "poorest")]


def ordering():
    n = rint(4, 6)
    P = names(n)
    _, more, less, most, least = pick(THM)
    o = random.sample(P, n)        # most -> least
    pairs = [(o[i], o[i + 1]) for i in range(n - 1)]
    extra = [(o[i], o[j]) for i in range(n) for j in range(i + 2, n)]
    st = pairs + random.sample(extra, min(len(extra), rint(0, 2)))
    random.shuffle(st)
    q = " ".join(f"{x} is {more} than {y}." if random.random() < .5 else f"{y} is {less} than {x}." for x, y in st)
    S = ["Write each fact as X > Y (X is " + more + "): " + ", ".join(f"{x} > {y}" for x, y in st) + ".", "Chain them: " + " > ".join(o) + "."]
    i = rint(0, n - 1)
    w = f"the {most}" if i == 0 else f"the {least}" if i == n - 1 else f"the {ORD[i + 1]} {most}"
    if random.random() < .2:
        x, y = sorted(random.sample(range(n), 2))
        if random.random() < .5:
            return row("ordering", "integer", f"{q} How many of them are {more} than {o[y]}?", S + [f"{y} people come before {o[y]}."], y)
    return row("ordering", "name", f"{pick(['', 'Compare ' + join(P) + '. '])}{q} Who is {w}?", S + [f"So {w} is {o[i]}."], o[i])


def race():
    n = rint(5, 7)
    P = names(n)
    truth = {p: i + 1 for i, p in enumerate(random.sample(P, n))}
    ctx = pick(["race", "floor", "queue", "shelf"])

    def clue(t):
        a, b = random.sample(P, 2)
        A, B = t[a], t[b]
        k = rint(0, 6)
        if ctx == "race":
            if k == 0 and random.random() < .5: return Clue([a], lambda x, A=A: x == A, f"{a} finished {ORD[A]}.")
            if k == 1 and B - A == 1: return Clue([a, b], lambda x, y: y - x == 1, f"{a} finished immediately ahead of {b}.")
            if k == 2 and A < B: return Clue([a, b], lambda x, y: x < y, f"{a} finished before {b}.")
            if k == 3 and B - A == 2: return Clue([a, b], lambda x, y: y - x == 2, f"Exactly one runner finished between {a} and {b}, with {a} ahead.")
            if k == 4 and A not in (1, n): return Clue([a], lambda x: x not in (1, n), f"{a} was neither first nor last.")
            if k == 5: return Clue([a], lambda x, A=A: x % 2 == A % 2, f"{a} finished in an {'even' if A % 2 == 0 else 'odd'}-numbered position.")
        elif ctx == "floor":
            if k == 0 and random.random() < .5: return Clue([a], lambda x, A=A: x == A, f"{a} lives on floor {A}.")
            if k == 1 and B - A == 1: return Clue([a, b], lambda x, y: y - x == 1, f"{a} lives on the floor immediately below {b}.")
            if k == 2 and A > B: return Clue([a, b], lambda x, y: x > y, f"{a} lives somewhere above {b}.")
            if k == 3 and abs(A - B) >= 2:
                m = abs(A - B) - 1
                return Clue([a, b], lambda x, y, m=m: abs(x - y) == m + 1, f"There {'is' if m == 1 else 'are'} exactly {NUM[m]} floor{'s' if m > 1 else ''} between {a} and {b}.")
            if k == 4 and A not in (1, n): return Clue([a], lambda x: x not in (1, n), f"{a} lives neither on the top floor nor on the bottom floor.")
            if k == 5: return Clue([a], lambda x, A=A: x % 2 == A % 2, f"{a} lives on an {'even' if A % 2 == 0 else 'odd'}-numbered floor.")
        else:
            w = ("in front of", "behind") if ctx == "queue" else ("to the left of", "to the right of")
            if k == 0 and random.random() < .5: return Clue([a], lambda x, A=A: x == A, f"{a} is {ORD[A]} {'in the queue' if ctx == 'queue' else 'from the left'}.")
            if k == 1 and B - A == 1: return Clue([a, b], lambda x, y: y - x == 1, f"{a} is directly {w[0]} {b}.")
            if k == 2 and A > B: return Clue([a, b], lambda x, y: x > y, f"{a} is somewhere {w[1]} {b}.")
            if k == 3 and abs(A - B) == 1: return Clue([a, b], lambda x, y: abs(x - y) == 1, f"{a} and {b} are next to each other.")
            if k == 4 and A not in (1, n): return Clue([a], lambda x: x not in (1, n), f"{a} is not at either end.")
            if k == 5 and abs(A - B) == 3: return Clue([a, b], lambda x, y: abs(x - y) == 3, f"Exactly two others are between {a} and {b}.")
        return None
    items = P
    slot = {"race": "position", "floor": "floor", "queue": "position", "shelf": "position"}[ctx]
    r = make_csp(P, list(range(1, n + 1)), truth, clue, slot)
    if not r:
        return None
    clues, L = r
    N = NUM[n]
    intro = {"race": f"{N.capitalize()} runners, {join(P)}, finished a race with no ties.",
             "floor": f"{N.capitalize()} people, {join(P)}, live on different floors of a {N}-storey building. The bottom floor is floor 1 and the top floor is floor {n}.",
             "queue": f"{N.capitalize()} people, {join(P)}, stand in a queue. The first person is at the front.",
             "shelf": f"{N.capitalize()} photographs, of {join(P)}, hang in a line on a wall. Left and right are as seen by the viewer."}[ctx]
    q = intro + "\n" + "\n".join(f"{i}. {c.text}" for i, c in enumerate(clues, 1)) + "\n"
    inv = {v: p for p, v in truth.items()}
    L.append("Final order from 1 to " + str(n) + ": " + ", ".join(inv[i] for i in range(1, n + 1)) + ".")
    fam = {"race": "race_order", "floor": "floors", "queue": "queue_order", "shelf": "line_order"}[ctx]
    if random.random() < .3:
        p = pick(P)
        w = {"race": f"In which position did {p} finish?", "floor": f"On which floor does {p} live?", "queue": f"What is {p}'s position from the front?", "shelf": f"What is the position of {p} from the left?"}[ctx]
        return row(fam, "integer", q + w, L + [f"{p} is at {truth[p]}."], truth[p])
    s = rint(1, n)
    w = {"race": f"Who finished {ORD[s]}?", "floor": f"Who lives on floor {s}?", "queue": f"Who is {ORD[s]} in the queue?", "shelf": f"Whose photograph is {ORD[s]} from the left?"}[ctx]
    return row(fam, "name", q + w, L + [f"Number {s} is {inv[s]}."], inv[s])


# ================================================================ logic
def knights():
    n = pick([2, 3, 3, 4])
    P = names(n)
    T = [rint(0, 1) for _ in P]
    K = pick([("knight", "knave", "On an island, knights always tell the truth and knaves always lie."),
              ("truth-teller", "liar", "In a village, everyone is either a truth-teller, who always tells the truth, or a liar, who always lies.")])

    def stm(i):
        j = pick([x for x in range(n) if x != i])
        k = rint(0, 4)
        nm = P[j]
        if k == 0: return (lambda t: t[j] == 1), f"{nm} is a {K[0]}"
        if k == 1: return (lambda t: t[j] == 0), f"{nm} is a {K[1]}"
        if k == 2: return (lambda t: t[i] == t[j]), f"{nm} and I are of the same type"
        if k == 3: return (lambda t: t[i] != t[j]), f"{nm} and I are of different types"
        c = rint(0, n)
        return (lambda t: sum(t) == c), f"exactly {c} of us {'is a' if c == 1 else 'are'} {K[0]}{'' if c == 1 else 's'}"
    for _ in range(80):
        S = [stm(i) for i in range(n)]
        sols = [t for t in itertools.product([1, 0], repeat=n) if all(S[i][0](t) == bool(t[i]) for i in range(n))]
        if len(sols) == 1:
            break
    else:
        return None
    sol = sols[0]
    q = f"{K[2]} You meet {join(P)}. " + " ".join(f'{P[i]} says, "{S[i][1][0].upper() + S[i][1][1:]}."' for i in range(n))
    L = [f"Check the possible cases (T = {K[0]}, L = {K[1]}). A T's statement must be true and an L's statement must be false."]
    f0 = 1 - sol[0]
    for t in sorted(itertools.product([1, 0], repeat=n), key=lambda t: (t[0] != f0, t != sol)):
        if n == 4 and len(L) > 10 and t != sol:
            continue
        bad = next((i for i in range(n) if S[i][0](t) != bool(t[i])), None)
        nm = ", ".join(f"{P[i]}={'T' if t[i] else 'L'}" for i in range(n))
        if bad is None:
            L.append(f"{nm}: every statement fits. This is the only consistent case.")
            break
        L.append(f"{nm}: {P[bad]} is {'T' if t[bad] else 'L'} but the statement would be {'false' if t[bad] else 'true'}. No.")
    if random.random() < .4:
        c = sum(sol)
        return row("knights_knaves", "integer", q + f" How many of them are {K[0]}s?", L + [f"Number of {K[0]}s = {c}."], c)
    if sum(sol) == 1 and random.random() < .8:
        a = P[sol.index(1)]
        return row("knights_knaves", "name", q + f" Who is the only {K[0]}?", L + [f"The only {K[0]} is {a}."], a)
    if sum(sol) == n - 1 and random.random() < .8:
        a = P[sol.index(0)]
        return row("knights_knaves", "name", q + f" Who is the only {K[1]}?", L + [f"The only {K[1]} is {a}."], a)
    i = rint(0, n - 1)
    a = K[0] if sol[i] else K[1]
    return row("knights_knaves", "word", q + f" What is {P[i]}, a {K[0]} or a {K[1]}?", L + [f"{P[i]} is a {a}."], a)


def culprit():
    n = pick([3, 4, 4, 5])
    P = names(n)
    act = pick(["broke the window", "ate the cake", "took the book", "hid the keys", "left the gate open", "spilled the paint"])
    m = pick([1, 1, n - 1])     # number of true statements
    for _ in range(60):
        S = []
        for i in range(n):
            j = rint(0, n - 1)
            k = rint(0, 1)
            if j == i:
                S.append(((lambda c, i=i: c != i), f'"I did not do it."') if k or random.random() < .9 else ((lambda c, i=i: c == i), '"I did it."'))
            elif k:
                S.append(((lambda c, j=j: c == j), f'"{P[j]} did it."'))
            else:
                S.append(((lambda c, j=j: c != j), f'"{P[j]} did not do it."'))
        ok = [c for c in range(n) if sum(f(c) for f, _ in S) == m]
        if len(ok) == 1 and len({s for _, s in S}) > 1:
            break
    else:
        return None
    c0 = ok[0]
    q = f"Exactly one of {join(P)} {act}. Questioned about it, they said:\n" + "\n".join(f"{P[i]}: {S[i][1]}" for i in range(n)) + \
        f"\nExactly {'one' if m == 1 else NUM[m]} of these statements {'is' if m == 1 else 'are'} true. Who {act}?"
    L = ["Suppose each person did it and count the true statements."]
    for c in range(n):
        t = [P[i] for i in range(n) if S[i][0](c)]
        L.append(f"If {P[c]}: true statements by {join(t) if t else 'nobody'} ({len(t)}). {'Fits.' if len(t) == m else 'No.'}")
    return row("who_did_it", "name", q, L + [f"So it was {P[c0]}."], P[c0])


NOUN = "roses flowers cats dogs birds tables chairs books pens doctors singers dancers teachers poets painters engineers cars trains rivers lakes mangoes fruits stones coins kings actors farmers students".split()


def syllogism():
    """Valid / invalid categorical syllogisms, decided by exhaustive model checking on Venn regions."""
    A, B, C = random.sample(NOUN, 3)
    def s(t, x, y):
        return {"a": f"All {x} are {y}", "e": f"No {x} are {y}", "i": f"Some {x} are {y}", "o": f"Some {x} are not {y}"}[t]
    def h(t, i, j, m):
        r = [z for z in range(1, 8) if m >> z & 1]
        I = lambda z, k: z >> k & 1
        if t == "a": return all(I(z, j) for z in r if I(z, i))
        if t == "e": return not any(I(z, i) and I(z, j) for z in r)
        if t == "i": return any(I(z, i) and I(z, j) for z in r)
        return any(I(z, i) and not I(z, j) for z in r)
    t1, t2, t3 = pick("aaaeio"), pick("aaaeio"), pick("aeio")
    p1 = (0, 1) if random.random() < .75 else (1, 0)
    p2 = (1, 2) if random.random() < .75 else (2, 1)
    p3 = (0, 2) if random.random() < .75 else (2, 0)
    nm = [A, B, C]
    mods = []
    for m in range(0, 256, 2):
        if all(any(m >> z & 1 and z >> k & 1 for z in range(1, 8)) for k in range(3)) and h(t1, *p1, m) and h(t2, *p2, m):
            mods.append(m)
    if not mods:
        return None
    v = [h(t3, *p3, m) for m in mods]
    f = lambda t, p: s(t, nm[p[0]], nm[p[1]])
    st, con = [f(t1, p1), f(t2, p2)], f(t3, p3)
    nv = all(v)
    if not nv and random.random() < .5:
        return None
    if nv:
        ex = {"a": "each member of the first group is forced into the second", "e": "the two groups are kept completely apart", "i": "at least one member is forced to be in both groups", "o": "at least one member of the first group is forced to lie outside the second"}[t3]
        why = [f"Link the statements through '{B}': {st[0]}; {st[1].lower() if False else st[1]}.", f"In every diagram that satisfies both, {ex}.", f"So '{con}' must hold."]
    else:
        m = next(m for m, x in zip(mods, v) if not x)
        reg = [" and ".join(nm[k] if z >> k & 1 else f"not {nm[k]}" for k in range(3)) for z in range(1, 8) if m >> z & 1]
        why = [f"Look for a counterexample. Take one object of each of these kinds: " + "; ".join(reg) + ".", f"Then '{st[0]}' and '{st[1]}' are both true, but '{con}' is false.", "So the conclusion does not necessarily follow."]
    q = pick([f"Statements: {st[0]}. {st[1]}. Conclusion: {con}. Assuming each group has at least one member, does the conclusion necessarily follow from the statements?",
              f"Assume these statements are true and that every group mentioned is non-empty: {st[0]}. {st[1]}. Does it definitely follow that {con[0].lower() + con[1:]}?"])
    return row("syllogism", "word", q, why, "yes" if nv else "no", YN)


def conditional():
    ev = random.sample(["it rains", "the match is cancelled", "the shop is closed", "the bell rings", "the train is late", "the lamp is on", "the gate is locked", "the road is wet", "the alarm sounds", "the bus is full"], 4)
    n = rint(1, 3)
    neg = lambda s: s.replace(" is ", " is not ") if " is " in s else {"it rains": "it does not rain", "the bell rings": "the bell does not ring", "the alarm sounds": "the alarm does not sound"}[s]
    rules = [f"If {ev[i]}, then {ev[i + 1]}." for i in range(n)]
    k = rint(0, 3)
    a, b = ev[0], ev[n]
    ch = " -> ".join(ev[:n + 1])
    if k == 0:
        f, g, ans, w = a, b, "yes", f"Start from '{a}' and follow the rule{'s' if n > 1 else ''} forward: {ch}. So '{b}' must be true."
    elif k == 1:
        f, g, ans, w = neg(b), neg(a), "yes", f"The contrapositive reverses the chain {ch}: if '{b}' is false then '{a}' must be false."
    elif k == 2:
        f, g, ans, w = b, a, "no", f"The rule{'s' if n > 1 else ''} only go{'' if n > 1 else 'es'} forward: {ch}. '{b[0].upper() + b[1:]}' could have another cause, so '{a}' need not be true."
    else:
        f, g, ans, w = neg(a), neg(b), "no", f"The chain {ch} says nothing about what happens when '{a}' is false, so '{b}' could still be true."
    r = rules[:]
    random.shuffle(r)
    return row("conditional", "word", " ".join(r) + f" It is known that {f}. Does it necessarily follow that {g}?", [w], ans, YN)


def lying_days():
    a = names(1)[0]
    d = rint(0, 6)
    L = sorted(random.sample(range(7), rint(2, 4)))
    lie = lambda x: x % 7 in L
    pat = [("Yesterday was one of my lying days", lambda t: lie(t - 1)), ("Tomorrow is one of my lying days", lambda t: lie(t + 1)), ("Yesterday was one of my truth-telling days", lambda t: not lie(t - 1)),
           ("Tomorrow is one of my truth-telling days", lambda t: not lie(t + 1))]
    k = rint(0, 1)
    if k:
        x = rint(0, 6)
        y = rint(0, 6)
        s1, s2 = (f"Today is {DAYS[x]}", lambda t: t == x), pick(pat)
    else:
        s1, s2 = random.sample(pat, 2)
    ok = [t for t in range(7) if all(f(t) != lie(t) for _, f in (s1, s2))]
    if len(ok) != 1:
        return None
    S = []
    for t in range(7):
        st = "liar day" if lie(t) else "truth day"
        bad = next((s for s, f in (s1, s2) if f(t) == lie(t)), None)
        S.append(f"{DAYS[t]} ({st}): " + ("both statements fit." if bad is None else f"'{bad}' would be {'true' if lie(t) else 'false'}, not allowed."))
    return row("lying_days", "day", f"{a} always lies on {join([DAYS[x] for x in L])} and tells the truth on the other days of the week. Today {a} says: \"{s1[0]}.\" and \"{s2[0]}.\" What day is it today?", S, DAYS[ok[0]])


def boxes():
    c = random.sample(["red", "blue", "green", "yellow", "white"], 3)
    it = pick(["gold coin", "prize", "ring", "key"])
    for _ in range(50):
        g = rint(0, 2)
        S = []
        for i in range(3):
            j = rint(0, 2)
            S.append(((lambda x, j=j: x == j), f"The {it} is in the {c[j]} box") if random.random() < .5 else ((lambda x, j=j: x != j), f"The {it} is not in the {c[j]} box"))
        m = pick([1, 2])
        ok = [x for x in range(3) if sum(f(x) for f, _ in S) == m]
        if len(ok) == 1 and len({s for _, s in S}) == 3:
            break
    else:
        return None
    g = ok[0]
    L = []
    for x in range(3):
        t = [c[i] for i in range(3) if S[i][0](x)]
        L.append(f"If it is in the {c[x]} box, the true labels are: {join(t) if t else 'none'} ({len(t)}). {'Fits.' if len(t) == m else 'No.'}")
    return row("box_labels", "word", f"A {it} is hidden in one of three boxes. " + " ".join(f"The label on the {c[i]} box says: \"{S[i][1]}.\"" for i in range(3)) + f" Exactly {'one label is' if m == 1 else 'two labels are'} true. Which box holds the {it}?", L, c[g], "Answer with just the colour of the box.")


def houses():
    """Small zebra puzzle: people, one or two attributes, houses 1..n."""
    n = pick([3, 4, 4])
    P = names(n)
    A = random.sample(["red", "blue", "green", "yellow", "white", "pink"], n)
    B = random.sample(["cat", "dog", "parrot", "rabbit", "goldfish", "turtle"], n)
    items = P + A + (B if n == 3 or random.random() < .5 else [])
    kind = {**{x: 0 for x in P}, **{x: 1 for x in A}, **{x: 2 for x in B}}
    T = {}
    for k in range(3):
        g = [x for x in items if kind[x] == k]
        for i, x in enumerate(random.sample(g, len(g)), 1):
            T[x] = i
    ref = lambda x: x if kind[x] == 0 else f"the person in the {x} house" if kind[x] == 1 else f"the owner of the {x}"
    up = lambda s: s[0].upper() + s[1:]
    groups = [[x for x in items if kind[x] == k] for k in range(3)]
    groups = [g for g in groups if g]
    worlds = [dict(zip(sum(groups, []), sum(map(list, w), []))) for w in itertools.product(*[list(itertools.permutations(range(1, n + 1))) for _ in groups])]

    def clue():
        a, b = random.sample(items, 2)
        x, y = T[a], T[b]
        if kind[a] != kind[b] and x == y:
            if kind[a] == 0: return (lambda t: t[a] == t[b]), f"{a} lives in the {b} house" if kind[b] == 1 else f"{a} owns the {b}"
            return (lambda t: t[a] == t[b]), f"{up(ref(a))} is also {ref(b)}" if kind[b] else f"{b} is {ref(a)}"
        k = rint(0, 4)
        if k == 0 and random.random() < .5: return (lambda t: t[a] == x), f"{up(ref(a))} lives in house {x}"
        if k == 1 and y - x == 1: return (lambda t: t[b] - t[a] == 1), f"{up(ref(a))} lives immediately to the left of {ref(b)}"
        if k == 2 and abs(x - y) == 1: return (lambda t: abs(t[b] - t[a]) == 1), f"{up(ref(a))} lives next door to {ref(b)}"
        if k == 3 and kind[a] != kind[b] and x != y: return (lambda t: t[a] != t[b]), f"{up(ref(a))} is not {ref(b)}"
        if k == 4 and x < y: return (lambda t: t[a] < t[b]), f"{up(ref(a))} lives somewhere to the left of {ref(b)}"
        return None
    cl, W = [], worlds
    for _ in range(60):
        c = clue()
        if not c: continue
        W2 = [w for w in W if c[0](w)]
        if len(W2) < len(W):
            cl.append(c)
            W = W2
        if len(W) == 1: break
    if len(W) != 1: return None
    for c in list(cl):
        r = [d for d in cl if d is not c]
        if sum(all(d[0](w) for d in r) for w in worlds) == 1: cl = r
    if len(cl) > 9: return None
    random.shuffle(cl)
    # solution: report what becomes certain after each clue
    W, known, L = worlds, {}, []
    pend = list(range(len(cl)))
    used = []
    while pend:
        best = None
        for i in pend:
            w2 = [w for w in W if cl[i][0](w)]
            if best is None or len(w2) < len(best[1]): best = (i, w2)
        i, W = best
        pend.remove(i)
        new = [x for x in items if x not in known and len({w[x] for w in W}) == 1]
        for x in new: known[x] = W[0][x]
        if new:
            L.append(f"Using clue {i + 1}{' with the earlier facts' if L else ''}: " + ", ".join(f"{x} = house {known[x]}" for x in new) + ".")
        else:
            x = min((x for x in items if x not in known), key=lambda x: len({w[x] for w in W}))
            if len({w[x] for w in W}) == n: continue
            L.append(f"Clue {i + 1} leaves {x} in house {join(sorted({w[x] for w in W}), 'or')}.")
    q = f"{NUM[n].capitalize()} houses in a row are numbered 1 to {n} from left to right. {join(P)} live in them, one per house. The houses are painted {join(sorted(A))}, each a different colour." + (f" Each person owns a different pet: {join(sorted(B))}." if len(groups) == 3 else "")
    q += "\n" + "\n".join(f"{i}. {c[1]}." for i, c in enumerate(cl, 1)) + "\n"
    a = pick(items)
    if kind[a] == 0:
        k = pick([k for k in (1, 2) if any(kind[x] == k for x in items)])
        v = next(x for x in items if kind[x] == k and T[x] == T[a])
        return row("houses", "word", q + (f"What colour is {a}'s house?" if k == 1 else f"Which pet does {a} own?"), L + [f"{a} and {v} are both at house {T[a]}."], v)
    v = next(x for x in P if T[x] == T[a])
    return row("houses", "name", q + (f"Who lives in the {a} house?" if kind[a] == 1 else f"Who owns the {a}?"), L + [f"{v} and {a} are both at house {T[a]}."], v)


def inequality():
    V = random.sample("ABCDEFGHKLMNPQRST", 5)
    sg = pick([">", "<"])
    ops = [pick([sg, sg, sg + "=", "="]) for _ in range(4)]
    if random.random() < .25: ops[rint(1, 2)] = {">": "<", "<": ">"}[sg]
    ch = V[0] + "".join(f" {o} {v}" for o, v in zip(ops, V[1:]))
    i, j = sorted(random.sample(range(5), 2))
    seg = ops[i:j]
    ds = {o[0] for o in seg if o != "="}
    q0 = pick([">", "<", ">=", "<="])
    if len(ds) == 2: rel = "none"
    elif not ds: rel = "="
    else: rel = next(iter(ds)) if any(o in "><" for o in seg) else next(iter(ds)) + "="
    ok = {"none": [], "=": [">=", "<="], ">": [">", ">="], "<": ["<", "<="], ">=": [">="], "<=": ["<="]}[rel]
    a = "yes" if q0 in ok else "no"
    sub = V[i] + "".join(f" {o} {v}" for o, v in zip(seg, V[i + 1:j + 1]))
    why = {"none": "the signs point in opposite directions, so nothing certain follows", "=": f"they are equal"}.get(rel, f"the strongest certain relation is {V[i]} {rel} {V[j]}")
    return row("inequality", "word", f"Given {ch}, is the conclusion {V[i]} {q0} {V[j]} definitely true?", [f"Relevant part: {sub}.", f"Here {why}.", f"So '{V[i]} {q0} {V[j]}' is {'certain' if a == 'yes' else 'not certain'}."], a, YN)


# ================================================================ state tracking / procedures
def swaps():
    n = rint(3, 6)
    P = names(n)
    kind, obj = pick([("ball", ["red ball", "blue ball", "green ball", "yellow ball", "black ball", "white ball"]), ("book", ["novel", "atlas", "dictionary", "cookbook", "diary", "comic"]),
                      ("gift", ["watch", "scarf", "mug", "lamp", "puzzle", "hat"])])
    o = random.sample(obj, n)
    h = dict(zip(P, o))
    q = f"{join(P)} each hold one {kind}. At the start, " + join([f"{p} has the {h[p]}" for p in P]) + "."
    S = ["Start: " + ", ".join(f"{p}: {h[p]}" for p in P) + "."]
    for i in range(rint(3, 7)):
        a, b = random.sample(P, 2)
        q += f" {pick(['Then', 'Next,', 'After that,']) if i else 'First,'} {a} and {b} swap."
        h[a], h[b] = h[b], h[a]
        S.append(f"{a} <-> {b}: " + ", ".join(f"{p}: {h[p]}" for p in P) + ".")
    p = pick(P)
    if random.random() < .5:
        return row("object_swaps", "name", q + f" Who has the {h[p]} at the end?", S, p)
    return row("object_swaps", "word", q + f" What does {p} have at the end?", S, h[p], "Answer with just the name of the object.")


def machine():
    """Word/number arrangement machine: one item moved per step."""
    n = rint(5, 7)
    X = random.sample(range(10, 99), n)
    asc = random.random() < .5
    s = X[:]
    steps = []
    tgt = sorted(X, reverse=not asc)
    for i, t in enumerate(tgt):
        if s[i] != t:
            s = s[:i] + [t] + [x for x in s[i:] if x != t]
            steps.append(s[:])
    if len(steps) < 2: return None
    q = f"A machine rearranges a line of numbers. In each step it takes the {'smallest' if asc else 'largest'} number that is not yet in its final place and moves it to the leftmost unsorted position, shifting the others right. It stops when the numbers are in {'ascending' if asc else 'descending'} order. If a number is already in place, no step is used for it. Input: {' '.join(map(str, X))}."
    S = [f"Step {i}: {' '.join(map(str, x))}" for i, x in enumerate(steps, 1)]
    if random.random() < .35: return row("sorting_machine", "integer", q + " How many steps are needed?", S + [f"The order is complete after {len(steps)} steps."], len(steps))
    k, j = rint(1, len(steps)), rint(1, n)
    return row("sorting_machine", "integer", q + f" Which number is {ORD[j]} from the left after step {k}?", S[:k] + [f"Position {j} holds {steps[k - 1][j - 1]}."], steps[k - 1][j - 1])


def josephus():
    n, k = rint(5, 9), pick([2, 2, 3])
    P = names(n)
    alive, i, S = P[:], 0, []
    while len(alive) > 1:
        i = (i + k - 1) % len(alive)
        o = alive.pop(i)
        i %= len(alive)
        S.append(f"{o} is out; left: {', '.join(alive)}.")
    return row("elimination_circle", "name", f"{join(P)} stand in a circle in this order. Counting starts with {P[0]} and goes round in this order; every {ORD[k]} person counted leaves the circle, and counting continues with the next person. Who is the last one left?", S, alive[0])


def stack_queue():
    k = pick(["stack", "queue"])
    X = random.sample(["plate A", "plate B", "plate C", "plate D", "plate E", "plate F"], 6)
    s, q, S, j = [], [], [], 0
    for _ in range(rint(5, 8)):
        if (random.random() < .62 or not s) and j < 6:
            s.append(X[j]); q.append(f"put {X[j]} " + ("on top of the stack" if k == "stack" else "at the back of the line")); S.append(f"Add {X[j][-1]}: {' '.join(x[-1] for x in s)}"); j += 1
        elif s:
            r = s.pop() if k == "stack" else s.pop(0)
            q.append("remove the plate " + ("on top" if k == "stack" else "at the front")); S.append(f"Remove {r[-1]}: {' '.join(x[-1] for x in s) or 'empty'}")
    if not s: return None
    a = (s[-1] if k == "stack" else s[0])[-1]
    return row("stack_queue", "name", f"Starting with an empty {'stack' if k == 'stack' else 'line'} of plates, do the following in order: " + "; ".join(q) + f". Which plate is {'on top' if k == 'stack' else 'at the front'} at the end?",
               [("Write the stack from bottom to top." if k == "stack" else "Write the line from front to back.")] + S, a, "Answer with just the letter of the plate.")


def grid_robot():
    n = rint(4, 6)
    r, c = rint(1, n), rint(1, n)
    q = f"A token stands on a {n} x {n} grid at row {r}, column {c}. Rows are numbered from top to bottom and columns from left to right. It ignores any move that would take it off the grid. It moves: "
    S, M = [f"Start (row {r}, column {c})."], []
    for _ in range(rint(5, 8)):
        m = pick(["up", "down", "left", "right"])
        M.append(m)
        a, b = r + (m == "down") - (m == "up"), c + (m == "right") - (m == "left")
        if 1 <= a <= n and 1 <= b <= n:
            r, c = a, b
            S.append(f"{m}: ({r}, {c}).")
        else:
            S.append(f"{m}: off the grid, stay at ({r}, {c}).")
    w = pick(["row", "column"])
    return row("grid_moves", "integer", q + ", ".join(M) + f". In which {w} is the token at the end?", S, r if w == "row" else c)


def register():
    x = rint(1, 20)
    q, S = [], [f"Start: {x}."]
    for _ in range(rint(4, 7)):
        k = rint(0, 4)
        y = x
        if k == 0: d = rint(2, 15); x += d; q.append(f"add {d}"); S.append(f"{y} + {d} = {x}.")
        elif k == 1 and x > 3: d = rint(1, x - 1); x -= d; q.append(f"subtract {d}"); S.append(f"{y} - {d} = {x}.")
        elif k == 2 and x < 200: d = pick([2, 3]); x *= d; q.append("double it" if d == 2 else "triple it"); S.append(f"{y} x {d} = {x}.")
        elif k == 3:
            if x % 2 == 0: x //= 2; S.append(f"{y} is even: halve it to get {x}.")
            else: x += 1; S.append(f"{y} is odd: add 1 to get {x}.")
            q.append("if the number is even, halve it, otherwise add 1")
        else:
            s = sum(map(int, str(x))); x += s; q.append("add the sum of its digits"); S.append(f"Digit sum of {y} is {s}: {y} + {s} = {x}.")
    return row("number_steps", "integer", f"Start with the number {q and S[0][7:-1]}. Carry out these steps in order: " + "; ".join(q) + ". What is the final number?", S, x)


def string_ops():
    w = pick("PLANET GARDEN MARKET SILVER BRIDGE CANDLE ORANGE WINDOW FOREST PENCIL MONKEY TEMPLE ROCKET BASKET JUNGLE DRAGON HAMMER VIOLET".split())
    o, q, S = w, [], []
    for k in random.sample(range(6), rint(2, 4)):
        p = w
        if k == 0: w = w[::-1]; q.append("reverse the letters")
        elif k == 1: w = w[1:] + w[0]; q.append("move the first letter to the end")
        elif k == 2: w = w[-1] + w[1:-1] + w[0]; q.append("swap the first and last letters")
        elif k == 3:
            w = "".join(x for x in w if x not in "AEIOU"); q.append("delete all vowels (A, E, I, O, U)")
        elif k == 4: w = "".join(w[i:i + 2][::-1] for i in range(0, len(w), 2)); q.append("swap the letters in each consecutive pair (1st with 2nd, 3rd with 4th, and so on; a letter without a partner stays)")
        else: w = "".join(sorted(w)); q.append("arrange the letters in alphabetical order")
        if len(w) < 3: return None
        S.append(f"{q[-1][0].upper() + q[-1][1:].split(' (')[0]}: {' '.join(p)} -> {w}.")
    return row("string_steps", "sequence", f"Take the word {o} and apply these steps in order: " + "; then ".join(q) + ". What is the result?", S, w)


# ================================================================ letters and words
def alphabet():
    k = rint(0, 5)
    A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if k == 0:
        i, d = rint(3, 24), rint(2, 10)
        s = pick([1, -1])
        if not 1 <= i + s * d <= 26: return None
        e = pick(["left", "right"])
        p = i if e == "left" else 27 - i
        t = i + s * d
        return row("alphabet", "word", f"In the English alphabet written A to Z from left to right, which letter is {ORD.get(d, nth(d))} to the {'right' if s > 0 else 'left'} of the {nth(p)} letter from the {e} end?",
                   ([f"The {nth(p)} letter from the right is number 27 - {p} = {i} from the left: {A[i - 1]}."] if e == "right" else [f"The {nth(p)} letter from the left is {A[i - 1]}."]) + [f"{i} {'+' if s > 0 else '-'} {d} = {t}: {A[t - 1]}."], A[t - 1], "Answer with just the letter.")
    w = pick("JOURNEY PLANET CAPTAIN FLOWER MACHINE KINGDOM STRANGE WEALTHY OBJECT CUSTOMER BRIGHT DOLPHIN HARVEST MONSTER QUALITY THUNDER VICTORY PAINTER SOLDIER CHAPTER".split())
    if k == 1:
        s = "".join(sorted(w))
        m = [c for a, c in zip(w, s) if a == c]
        return row("alphabet", "integer", f"If the letters of the word {w} are arranged in alphabetical order, how many letters stay in their original position?",
                   [f"Original: {' '.join(w)}", f"Sorted:   {' '.join(s)}", f"Same position: {', '.join(m) if m else 'none'}, so {len(m)}."], len(m))
    if k == 2:
        pr = [(i, j) for i in range(len(w)) for j in range(i + 1, len(w)) if abs(ord(w[i]) - ord(w[j])) == j - i]
        S = ["Alphabet positions: " + ", ".join(f"{c}={ord(c) - 64}" for c in w) + ".", "A pair works if the difference of positions in the alphabet equals the difference of places in the word."]
        for i in range(len(w) - 1):
            g = [w[j] for a, j in pr if a == i]
            S.append(f"{w[i]}: " + (", ".join(f"with {x} yes" for x in g) if g else "none") + ".")
        return row("alphabet", "integer", f"How many pairs of letters in the word {w} have exactly as many letters between them in the word (in either direction) as they have in the English alphabet?", S + [f"Total = {len(pr)}."], len(pr))
    if k == 3:
        W = random.sample("plane plant planet plate play player pleat plenty pledge plot plough pluck plum plump plunge plural plush".split(), 5)
        s = sorted(W)
        i = rint(1, 5)
        return row("dictionary_order", "word", f"If the words {join(W)} are arranged as in a dictionary, which word comes {ORD[i]}?", ["Compare letter by letter.", "Order: " + ", ".join(s) + ".", f"Number {i} is {s[i - 1]}."], s[i - 1])
    if k == 4:
        n = rint(14, 24)
        X = [rint(1, 9) for _ in range(n)]
        t = rint(3, 8)
        rule, txt = pick([(lambda i: X[i] == t and i and X[i - 1] % 2 == 0, f"are {t} and are immediately preceded by an even digit"), (lambda i: X[i] == t and i < n - 1 and X[i + 1] % 2 == 1, f"are {t} and are immediately followed by an odd digit"),
                          (lambda i: X[i] % 2 == 0 and i and X[i - 1] % 2 == 1, "are even and are immediately preceded by an odd digit")])
        ix = [i for i in range(n) if rule(i)]
        return row("digit_scan", "integer", f"Look at the digits {' '.join(map(str, X))}. How many digits {txt}?", ["Go from left to right and list each match with its neighbours: " + ("; ".join(f"place {i + 1}: " + " ".join(map(str, X[max(0, i - 1):i + 2])) for i in ix) if ix else "none") + ".", f"Count = {len(ix)}."], len(ix))
    v = {c: ord(c) - 64 for c in A}
    a, b = random.sample(["CAT", "DOG", "SUN", "PEN", "CUP", "BAG", "FAN", "HEN", "JAM", "KEY", "MAP", "NET", "BOX", "TOP"], 2)
    m = pick([1, 2])
    f = lambda x: sum(v[c] for c in x) * m
    return row("alphabet", "integer", f"If A = {m}, B = {2 * m}, C = {3 * m} and so on up to Z = {26 * m}, what is the value of {a} + {b}, where a word's value is the sum of its letters?",
               [f"{x}: " + " + ".join(str(v[c] * m) for c in x) + f" = {f(x)}." for x in (a, b)] + [f"{f(a)} + {f(b)} = {f(a) + f(b)}."], f(a) + f(b))


CATS = {"fruits": "apple mango banana grape papaya cherry guava".split(), "vegetables": "carrot potato spinach cabbage onion radish".split(), "animals": "tiger horse rabbit camel sheep goat".split(), "birds": "crow parrot eagle sparrow pigeon owl".split(),
        "metals": "iron copper silver gold zinc tin".split(), "planets": "Mars Venus Saturn Jupiter Neptune Mercury".split(), "musical instruments": "violin flute guitar piano drum trumpet".split(), "tools": "hammer saw drill spanner chisel pliers".split(),
        "colours": "red blue green yellow purple brown".split(), "vehicles": "car bus truck bicycle scooter van".split()}


def odd_one():
    k = rint(0, 3)
    if k == 0:
        a, b = random.sample(list(CATS), 2)
        w = random.sample(CATS[a], 4)
        o = pick(CATS[b])
        x = w + [o]
        random.shuffle(x)
        return row("odd_one_out", "word", f"Which word does not belong with the others: {', '.join(x)}?", [f"{', '.join(w)} are {a}.", f"{o} belongs to {b}."], o)
    P = [p for p in range(11, 100) if all(p % d for d in range(2, p))]
    if k == 1: g, b, t = random.sample(P, 4), pick([51, 57, 87, 91, 39, 33, 77, 69, 93]), "prime"
    elif k == 2: g, b, t = [i * i for i in random.sample(range(4, 16), 4)], None, "a perfect square"
    else:
        m = pick([7, 8, 9, 11, 13]); g, b, t = [m * i for i in random.sample(range(3, 14), 4)], None, f"a multiple of {m}"
    if b is None:
        b = pick(g) + pick([-2, -1, 1, 2, 3])
        if (k == 2 and math.isqrt(b) ** 2 == b) or (k == 3 and b % m == 0) or b in g: return None
    x = g + [b]
    random.shuffle(x)
    d = next((q for q in range(2, b) if b % q == 0), None)
    return row("odd_one_out", "integer", f"Four of these five numbers share a property. Which one is the odd one out: {', '.join(map(str, x))}?", [f"{', '.join(map(str, g))}: each is {t}.", f"{b} is not" + (f" ({b} = {d} x {b // d})" if k == 1 else "") + "."], b)


def analogy():
    F = [("n^2 + {c}", lambda n, c: n * n + c), ("n^2 - {c}", lambda n, c: n * n - c), ("n x {c}", lambda n, c: n * c), ("n^3 + {c}", lambda n, c: n ** 3 + c), ("n x (n + {c})", lambda n, c: n * (n + c)), ("2n + {c}", lambda n, c: 2 * n + c), ("3n - {c}", lambda n, c: 3 * n - c)]
    t, f = pick(F)
    c = rint(1, 7)
    a, b, d = random.sample(range(3, 13), 3)
    fits = {g(d, e) for _, g in F for e in range(1, 60) if g(a, e) == f(a, c) and g(b, e) == f(b, c)}
    if len(fits) != 1: return None
    t = t.format(c=c)
    return row("number_analogy", "integer", f"The same rule links each pair: {a} : {f(a, c)}, {b} : {f(b, c)}, {d} : ?. Which number replaces the question mark?",
               [f"Try the rule {t}: " + f"{t.replace('n', str(a), 1) if '2n' not in t and '3n' not in t else t} for n = {a} gives {f(a, c)}; for n = {b} it gives {f(b, c)}. Both fit.", f"For n = {d}: {f(d, c)}."], f(d, c))


# ================================================================ grids, sets, operators
def matrix():
    k = rint(0, 4)
    f, t = [(lambda a, b: a + b, "first + second = third"), (lambda a, b: a * b, "first x second = third"), (lambda a, b: a * b + 1, "first x second + 1 = third"), (lambda a, b: 2 * a + b, "2 x first + second = third"), (lambda a, b: a * a + b, "first^2 + second = third")][k]
    R = [(rint(2, 9), rint(2, 12)) for _ in range(3)]
    if len({a for a, _ in R}) < 2: return None
    g = [[a, b, f(a, b)] for a, b in R]
    ax = pick(["row", "column"])
    if ax == "row": rows = [r[:] for r in g]; rows[2][2] = "?"
    else: rows = [list(x) for x in zip(*g)]; rows[2][2] = "?"
    return row("number_grid", "integer", f"In this grid the same rule holds in every {ax}. Find the missing number.\n" + "\n".join(" | ".join(map(str, r)) for r in rows) + "\n",
               [f"Read each {ax}: ({g[0][0]}, {g[0][1]}, {g[0][2]}) and ({g[1][0]}, {g[1][1]}, {g[1][2]}).", f"Both fit: {t}.", f"For ({g[2][0]}, {g[2][1]}): {g[2][2]}."], g[2][2])


def latin():
    n = 4
    base = [[(i + j) % n + 1 for j in range(n)] for i in range(n)]
    pr, pc, pv = random.sample(range(n), n), random.sample(range(n), n), random.sample(range(1, n + 1), n)
    g = [[pv[base[i][j] - 1] for j in pc] for i in pr]
    cells = [(i, j) for i in range(n) for j in range(n)]
    random.shuffle(cells)
    h = [r[:] for r in g]

    def run(h):
        h = [r[:] for r in h]
        L = []
        while any(0 in r for r in h):
            hit = None
            for i in range(n):
                for j in range(n):
                    if h[i][j] == 0:
                        rs, cs = {x for x in h[i] if x}, {h[r][j] for r in range(n) if h[r][j]}
                        o = set(range(1, n + 1)) - rs - cs
                        if len(o) == 1 and hit is None: hit = (i, j, o.pop(), sorted(rs), sorted(cs))
            if not hit: return None
            i, j, v, rs, cs = hit
            h[i][j] = v
            L.append(((i, j), f"Row {i + 1}, column {j + 1}: row has {rs or 'nothing'}, column has {cs or 'nothing'}, so it is {v}."))
        return L
    for i, j in cells:
        v = h[i][j]
        h[i][j] = 0
        if run(h) is None or sum(x == 0 for r in h for x in r) > 9: h[i][j] = v
    L = run(h)
    tgt = L[rint(len(L) // 2, len(L) - 1)][0]
    S = []
    for c, t in L:
        S.append(t)
        if c == tgt: break
    return row("latin_square", "integer", "Fill the 4 x 4 grid so that every row and every column contains 1, 2, 3 and 4 exactly once (_ marks an empty cell):\n" + "\n".join(" ".join(str(x) if x else "_" for x in r) for r in h) + f"\nWhich number goes in row {tgt[0] + 1}, column {tgt[1] + 1}?", S, g[tgt[0]][tgt[1]])


def magic():
    b = [[2, 7, 6], [9, 5, 1], [4, 3, 8]]
    if random.random() < .5: b = [r[::-1] for r in b]
    if random.random() < .5: b = [list(x) for x in zip(*b)]
    m, c = pick([1, 1, 2, 3]), rint(0, 12)
    b = [[x * m + c for x in r] for r in b]
    s = sum(b[0])
    i = rint(0, 2)
    full = b[i]
    cells = [(r, c) for r in range(3) for c in range(3) if r != i]
    t = pick(cells)
    # hide target, keep the rest of its row and one full row
    hide = {t} | set(random.sample([x for x in cells if x[0] != t[0]], 2))
    rw = [b[t[0]][k] for k in range(3) if k != t[1]]
    return row("magic_square", "integer", "In a magic square every row, column and diagonal has the same sum. Find the value of X.\n" + "\n".join(" ".join("X" if (r, k) == t else "_" if (r, k) in hide else str(b[r][k]) for k in range(3)) for r in range(3)) + "\n",
               [f"The complete row {i + 1} gives the magic sum: {' + '.join(map(str, full))} = {s}.", f"Row {t[0] + 1}: X = {s} - {rw[0]} - {rw[1]} = {b[t[0]][t[1]]}."], b[t[0]][t[1]])


def venn():
    a, b = random.sample(["tea", "coffee", "milk", "juice", "cricket", "football", "chess", "tennis"], 2)
    if (a in "tea coffee milk juice") != (b in "tea coffee milk juice"): return None
    v = pick(["like", "enjoy"])
    x, y, z, o = rint(3, 40), rint(3, 40), rint(2, 25), rint(0, 20)
    n = x + y + z + o
    if random.random() < .6:
        k = rint(0, 3)
        w, r, s = [(f"like neither", o, f"{n} - {x + y + z} = {o}"), (f"like only {a}", x, f"{x + z} - {z} = {x}"), (f"like exactly one of the two", x + y, f"({x + z} - {z}) + ({y + z} - {z}) = {x + y}"), (f"like both", z, f"{x + z} + {y + z} - {n - o} = {z}")][k]
        if k == 3:
            return row("venn", "integer", f"In a group of {n} people, {x + z} {v} {a}, {y + z} {v} {b} and {o} {v} neither. How many {v} both?", [f"At least one: {n} - {o} = {n - o}.", f"Both = {s}."], z)
        S = [f"At least one = {x + z} + {y + z} - {z} = {x + y + z}."] if k == 0 else []
        return row("venn", "integer", f"In a group of {n} people, {x + z} {v} {a}, {y + z} {v} {b} and {z} {v} both. How many {w.replace('like', v, 1)}?", S + [f"Answer: {s}."], r)
    c = pick(["dancing", "music", "painting"])
    r = [rint(1, 15) for _ in range(7)]        # only a, only b, only c, ab, bc, ac, abc
    A, B, C = r[0] + r[3] + r[5] + r[6], r[1] + r[3] + r[4] + r[6], r[2] + r[4] + r[5] + r[6]
    t = sum(r)
    ab, bc, ac = r[3] + r[6], r[4] + r[6], r[5] + r[6]
    return row("venn", "integer", f"Every person in a club {v}s at least one of {a}, {b} and {c}. {A} {v} {a}, {B} {v} {b}, {C} {v} {c}; {ab} {v} both {a} and {b}, {bc} both {b} and {c}, {ac} both {a} and {c}, and {r[6]} {v} all three. How many people are in the club?",
               [f"Inclusion-exclusion: {A} + {B} + {C} - {ab} - {bc} - {ac} + {r[6]}.", f"{A + B + C} - {ab + bc + ac} + {r[6]} = {t}."], t)


def _ev(nums, ops):
    n, o = [Fraction(x) for x in nums], list(ops)
    for grp in ("x/", "+-"):
        i = 0
        while i < len(o):
            if o[i] in grp:
                a, b = n[i], n[i + 1]
                if o[i] == "/" and b == 0: return None
                n[i:i + 2] = [a * b if o[i] == "x" else a / b if o[i] == "/" else a + b if o[i] == "+" else a - b]
                o.pop(i)
            else: i += 1
    return n[0]


def operators():
    if random.random() < .5:
        S4 = ["+", "-", "x", "/"]
        while True:
            m = dict(zip(S4, random.sample(S4, 4)))
            if any(k != v for k, v in m.items()): break
        for _ in range(100):
            n = [rint(1, 24) for _ in range(rint(4, 5))]
            o = [pick(S4) for _ in n[1:]]
            t = [m[x] for x in o]
            v = _ev(n, t)
            if v is not None and v.denominator == 1 and abs(v) < 500 and "/" in t: break
        else: return None
        nm = {"+": "+", "-": "-", "x": "x", "/": "/"}
        e = lambda n, o: str(n[0]) + "".join(f" {a} {b}" for a, b in zip(o, n[1:]))
        S, nn, oo = [f"Replace the signs: {e(n, t)}."], n[:], t[:]
        md = []
        i = 0
        N = [Fraction(x) for x in nn]
        while i < len(oo):
            if oo[i] in "x/":
                r = N[i] * N[i + 1] if oo[i] == "x" else N[i] / N[i + 1]
                S.append(f"{N[i]} {oo[i]} {N[i + 1]} = {r}.".replace("/ 1 =", "/ 1 =")); N[i:i + 2] = [r]; oo.pop(i)
            else: i += 1
        if oo: S.append(f"{N[0]}" + "".join(f" {a} {b}" for a, b in zip(oo, N[1:])) + f" = {v}.")
        return row("sign_swap", "integer", "In a new notation, " + ", ".join(f"'{k}' means '{x}'" for k, x in m.items()) + f". Using the usual order of operations, find the value of {e(n, o)}.", S, int(v))
    s = pick("@#$&")
    p, q, r = rint(1, 4), rint(1, 3), pick([0, 0, 1, 2, 5])
    k = rint(0, 2)
    f, t, st = [(lambda a, b: p * a + q * b + r, f"{p} x a + {q} x b" + (f" + {r}" if r else ""), lambda a, b: f"{p} x {a} + {q} x {b}" + (f" + {r}" if r else "")),
                (lambda a, b: a * b - p * a, f"a x b - {p} x a", lambda a, b: f"{a} x {b} - {p} x {a}"), (lambda a, b: a * a - q * b, f"a x a - {q} x b", lambda a, b: f"{a} x {a} - {q} x {b}")][k]
    a, b, c = rint(2, 9), rint(2, 9), rint(2, 9)
    u = f(a, b)
    if random.random() < .5: return row("custom_operator", "integer", f"The operation {s} is defined by a {s} b = {t}. What is ({a} {s} {b}) {s} {c}?", [f"{a} {s} {b} = {st(a, b)} = {u}.", f"{u} {s} {c} = {st(u, c)} = {f(u, c)}."], f(u, c))
    u = f(b, c)
    return row("custom_operator", "integer", f"The operation {s} is defined by a {s} b = {t}. What is {a} {s} ({b} {s} {c})?", [f"{b} {s} {c} = {st(b, c)} = {u}.", f"{a} {s} {u} = {st(a, u)} = {f(a, u)}."], f(a, u))


def balance():
    s = random.sample(["star", "moon", "sun", "leaf", "shell"], 3)
    a, b, c = rint(2, 6), rint(2, 6), rint(1, 9)
    k = rint(2, 9)
    if random.random() < .5:
        return row("balance", "integer", f"On a balance, 1 {s[0]} weighs the same as {a} {s[1]}s, and 1 {s[1]} weighs the same as {b} {s[2]}s. How many {s[2]}s balance {k} {s[0]}s?", [f"1 {s[0]} = {a} x {b} = {a * b} {s[2]}s.", f"{k} {s[0]}s = {k} x {a * b} = {k * a * b} {s[2]}s."], k * a * b)
    x, y, z = rint(1, 12), rint(1, 12), rint(1, 12)
    if len({x, y, z}) < 3: return None
    n = ["triangle", "square", "circle"]
    return row("balance", "integer", f"Three shapes stand for numbers. triangle + triangle = {2 * x}. triangle + square = {x + y}. square + circle + circle = {y + 2 * z}. What is triangle + square x circle? (Do multiplication first.)",
               [f"triangle = {2 * x}/2 = {x}.", f"square = {x + y} - {x} = {y}.", f"circle = ({y + 2 * z} - {y})/2 = {z}.", f"{x} + {y} x {z} = {x + y * z}."], x + y * z)


# ================================================================ space
def dice():
    k = rint(0, 2)
    if k == 0:
        t = rint(2, 6)
        top = rint(1, 6)
        v = 7 * t - top
        return row("dice", "integer", f"{NUM[t].capitalize()} ordinary dice (opposite faces add up to 7) are stacked in a tower on a table. The top face shows {top}. What is the total of all the horizontal faces that cannot be seen (including the one on the table)?",
                   [f"Each die's top and bottom faces add to 7: {t} x 7 = {7 * t}.", f"Only the top face {top} is visible: {7 * t} - {top} = {v}."], v)
    # custom die, two views share a face
    f = random.sample(["red", "blue", "green", "yellow", "white", "black"], 6)      # opposite: (0,1),(2,3),(4,5)
    if k == 1:
        a = f[0]
        adj = [f[2], f[4], f[3], f[5]]
        q = f"The six faces of a cube are painted {join(random.sample(f, 6))}, one colour each. The {a} face is adjacent to the {join(random.sample(adj, 4))} faces. Which colour is opposite the {a} face?"
        return row("dice", "word", q, [f"A face touches four faces and has one opposite face.", f"The only colour not listed and not {a} is {f[1]}."], f[1], "Answer with just the colour.")
    o = {1: 6, 6: 1, 2: 5, 5: 2, 3: 4, 4: 3}
    T, N, E = pick([(1, 2, 3), (2, 1, 4), (6, 5, 3), (3, 1, 2), (5, 1, 3)])
    q = f"An ordinary die (opposite faces add up to 7) has {T} on top, {N} on the north side and {E} on the east side. "
    S = [f"Start: top {T}, north {N}, east {E}, so bottom {7 - T}, south {7 - N}, west {7 - E}."]
    m = []
    for _ in range(rint(1, 4)):
        d = pick(["north", "east", "south", "west"])
        m.append(d)
        if d == "north": T, N = 7 - N, T
        elif d == "south": T, N = N, 7 - T
        elif d == "east": T, E = 7 - E, T
        else: T, E = E, 7 - T
        S.append(f"Roll {d}: top {T}, north {N}, east {E}.")
    return row("dice", "integer", q + "It is rolled over one edge " + ", then ".join(f"to the {x}" for x in m) + ". Which number is on top now?", S, T)


def cube_paint():
    n = rint(3, 7)
    k = rint(0, 3)
    v = [8, 12 * (n - 2), 6 * (n - 2) ** 2, (n - 2) ** 3][k]
    w = ["exactly three painted faces", "exactly two painted faces", "exactly one painted face", "no painted face"][k]
    s = ["These are the corner cubes: 8.", f"These lie on the 12 edges without the corners: 12 x ({n} - 2) = {v}.", f"These lie inside the 6 faces: 6 x ({n} - 2)^2 = {v}.", f"These form the inner cube: ({n} - 2)^3 = {v}."][k]
    return row("painted_cube", "integer", f"A cube is painted on all faces and then cut into {n ** 3} equal smaller cubes ({n} along each edge). How many small cubes have {w}?", [f"There are {n} small cubes per edge.", s], v)


def mirror():
    m = rint(0, 143) * 5
    if random.random() < .5: m = rint(1, 719)
    h, mi = divmod(m, 60)
    r = (720 - m) % 720
    f = lambda t: f"{(t // 60) or 12}:{t % 60:02d}"
    g = lambda t: f"{(t // 60) or 12:02d}:{t % 60:02d}"
    return row("mirror_clock", "time", f"The mirror image of an analogue clock without numbers appears to show {f(m)}. What is the actual time (between 1:00 and 12:59)?", ["A mirror swaps left and right, so actual time = 12:00 - shown time (11:60 - shown).", f"11:60 - {h}:{mi:02d} = {f(r)}."], g(r), "Answer in HH:MM format.")


def paths():
    r, c = rint(2, 5), rint(2, 5)
    v = math.comb(r + c, r)
    if random.random() < .5: return row("grid_paths", "integer", f"In a city with streets on a square grid, you must go {r} blocks north and {c} blocks east, moving only north or east. How many different routes are there?", [f"Each route is an arrangement of {r} N's and {c} E's.", f"C({r + c}, {r}) = {v}."], v)
    R, C = rint(3, 4), rint(3, 5)
    b = (rint(1, R), rint(1, C))
    if b in ((1, 1), (R, C)): return None
    d = [[0] * (C + 1) for _ in range(R + 1)]
    S = ["Count the ways to reach each cell = ways from above + ways from the left."]
    for i in range(1, R + 1):
        for j in range(1, C + 1):
            d[i][j] = 0 if (i, j) == b else 1 if (i, j) == (1, 1) else d[i - 1][j] + d[i][j - 1]
        S.append(f"Row {i}: " + " ".join(map(str, d[i][1:])))
    if d[R][C] == 0: return None
    return row("grid_paths", "integer", f"A robot moves on a grid with {R} rows and {C} columns from the top-left cell to the bottom-right cell, going only right or down. The cell in row {b[0]}, column {b[1]} is blocked. How many different paths are possible?", S, d[R][C])


def shortest():
    V = list("ABCDEF")[:rint(5, 6)]
    E = {}
    for i in range(len(V) - 1): E[(V[i], V[i + 1])] = rint(1, 12)
    for _ in range(rint(3, 5)):
        a, b = sorted(random.sample(V, 2))
        E.setdefault((a, b), rint(2, 20))
    D, done, S, par = {V[0]: 0}, set(), [], {}
    while len(done) < len(V):
        u = min((v for v in D if v not in done), key=lambda v: (D[v], v))
        done.add(u)
        up = []
        for (a, b), w in E.items():
            for x, y in ((a, b), (b, a)):
                if x == u and y not in done and D[u] + w < D.get(y, 10 ** 9): D[y] = D[u] + w; par[y] = u; up.append(f"{y} = {D[u]} + {w} = {D[y]}")
        S.append(f"Settle {u} ({D[u]})" + (": " + ", ".join(up) if up else "") + ".")
        if u == V[-1]: break
    e = list(E.items())
    random.shuffle(e)
    return row("shortest_route", "integer", "Two-way roads connect towns with these lengths in km: " + ", ".join(f"{a}-{b} {w}" for (a, b), w in e) + f". What is the length in km of the shortest route from {V[0]} to {V[-1]}?", S, D[V[-1]])


# ================================================================ counting and number puzzles
def counting():
    k = rint(0, 9)
    if k == 0:
        n = rint(5, 30); v = n * (n - 1) // 2
        return row("counting", "integer", f"At a party of {n} people, everyone shakes hands with everyone else exactly once. How many handshakes take place?", [f"n(n - 1)/2 = {n} x {n - 1} / 2 = {v}."], v)
    if k == 1:
        n = rint(5, 64)
        return row("counting", "integer", f"In a knockout tournament with {n} players, the loser of each match is out and there are no draws. How many matches are needed to find the champion?", [f"Each match removes one player, and {n} - 1 = {n - 1} must be removed."], n - 1)
    if k == 2:
        n, m = rint(4, 12), pick([1, 2])
        v = n * (n - 1) // 2 * m
        return row("counting", "integer", f"In a league of {n} teams, every team plays every other team {'once' if m == 1 else 'twice'}. How many matches are played?", [f"Pairs = {n} x {n - 1} / 2 = {n * (n - 1) // 2}.", f"Matches = {n * (n - 1) // 2} x {m} = {v}."], v)
    if k == 3:
        c = random.sample(["red", "blue", "black", "white", "green"], rint(2, 4))
        q = [rint(4, 15) for _ in c]
        m = pick([2, 3])
        v = len(c) * (m - 1) + 1
        if random.random() < .5: return row("pigeonhole", "integer", f"A dark drawer contains " + join([f"{x} {y}" for x, y in zip(q, c)]) + f" socks. How many socks must you take out, without looking, to be certain of having {m} of the same colour?", [f"Worst case: {m - 1} of each of the {len(c)} colours = {len(c) * (m - 1)} socks.", f"One more guarantees it: {v}."], v)
        t = rint(0, len(c) - 1)
        v = sum(q) - q[t] + 1
        return row("pigeonhole", "integer", "A bag contains " + join([f"{x} {y}" for x, y in zip(q, c)]) + f" balls. How many balls must be drawn, without looking, to be certain of getting at least one {c[t]} ball?", [f"Worst case: all the others come first: {sum(q)} - {q[t]} = {sum(q) - q[t]}.", f"One more: {v}."], v)
    if k == 4:
        h, r = rint(8, 60), 0
        r = rint(1, h - 1)
        L = 4 * r + 2 * (h - r)
        a = pick(["rabbits", "goats", "cows"])
        w = pick([a, "hens"])
        v = r if w == a else h - r
        return row("heads_legs", "integer", f"A farm has only hens and {a}. There are {h} heads and {L} legs. How many {w} are there?", [f"If all were hens there would be {2 * h} legs.", f"Extra legs = {L} - {2 * h} = {L - 2 * h}, and each of the {a} adds 2: {r} {a}."] + ([] if w == a else [f"Hens = {h} - {r} = {h - r}."]), v)
    if k == 5:
        n, g, e = rint(5, 40), rint(2, 10), pick([0, 1])
        L = (n - 1) * g
        return row("spacing", "integer", f"Trees are planted along a straight road {L} m long, {g} m apart, with a tree at both ends. How many trees are there?", [f"Gaps = {L}/{g} = {n - 1}.", f"Trees = gaps + 1 = {n}."], n) if e else row("spacing", "integer", f"How many cuts are needed to divide a {n * g} m rope into pieces of {g} m?", [f"Pieces = {n * g}/{g} = {n}.", f"Cuts = {n} - 1 = {n - 1}."], n - 1)
    if k == 6:
        up = rint(3, 6); dn = rint(1, up - 1); H = rint(10, 40)
        d = max(0, -(-(H - up) // (up - dn))) + 1
        return row("snail", "integer", f"A snail climbs a {H} m wall. Each day it climbs {up} m and each night it slips back {dn} m. On which day does it first reach the top?", [f"Net gain per full day = {up - dn} m.", f"Before the last climb it needs at least {H} - {up} = {H - up} m: ceil({H - up}/{up - dn}) = {d - 1} full days.", f"It reaches the top on day {d - 1} + 1 = {d}."], d)
    if k == 7:
        w = pick(["LEVEL", "APPLE", "LETTER", "BANANA", "TIGER", "MANGO", "COFFEE", "SUMMER", "PLANT", "GREEN"])
        import collections
        c = [x for x in collections.Counter(w).items() if x[1] > 1]
        v = math.factorial(len(w))
        for _, y in c: v //= math.factorial(y)
        return row("arrangements", "integer", f"In how many different ways can all the letters of the word {w} be arranged?", [f"{len(w)} letters" + (", with " + join([f"{a} repeated {b} times" for a, b in c]) if c else ", all different") + ".", f"{len(w)}!" + "".join(f" / {b}!" for _, b in c) + f" = {v}."], v)
    if k == 8:
        n = rint(3, 6); v = math.factorial(n)
        a, b = names(2)
        u = 2 * math.factorial(n - 1)
        return row("arrangements", "integer", f"{n} people, including {a} and {b}, sit in a row. In how many ways can they be seated if {a} and {b} must sit next to each other?", [f"Treat {a} and {b} as one block: {n - 1}! = {math.factorial(n - 1)} arrangements.", f"The block has 2 internal orders: 2 x {math.factorial(n - 1)} = {u}."], u)
    n = rint(2, 6)
    return row("hanoi", "integer", f"In the Tower of Hanoi puzzle with 3 pegs, what is the minimum number of moves needed to transfer {n} discs from one peg to another?", [f"2^{n} - 1 = {2 ** n - 1}."], 2 ** n - 1)


def digits():
    k = rint(0, 3)
    if k == 0:
        t, u = rint(1, 9), rint(0, 9)
        if t == u: return None
        s, d = t + u, abs(t - u)
        w = "larger" if t > u else "smaller"
        return row("digit_puzzle", "integer", f"The digits of a two-digit number add up to {s}. The tens digit is {d} {'more' if t > u else 'less'} than the units digit. What is the number?", [f"Let tens = t and units = u: t + u = {s} and t - u = {t - u}.", f"2t = {s + t - u}, so t = {t} and u = {u}.", f"The number is {t}{u}."], 10 * t + u)
    if k == 1:
        ds = random.sample(range(1, 10), 3)
        a, b = int("".join(map(str, sorted(ds, reverse=True)))), int("".join(map(str, sorted(ds))))
        return row("digit_puzzle", "integer", f"Using each of the digits {join(ds)} exactly once, form the largest and the smallest three-digit numbers. What is their difference?", [f"Largest {a}, smallest {b}.", f"{a} - {b} = {a - b}."], a - b)
    if k == 2:
        # find unique number in a range from properties
        lo = rint(1, 9) * 10
        hi = lo + rint(20, 60)
        m, r, d = rint(3, 9), 0, rint(4, 11)
        x = rint(lo, hi)
        r, s = x % m, x % d
        c = [y for y in range(lo, hi + 1) if y % m == r and y % d == s]
        if len(c) != 1 or m == d: return None
        l1 = [y for y in range(lo, hi + 1) if y % d == s]
        return row("remainders", "integer", f"A number between {lo} and {hi} (inclusive) leaves remainder {r} when divided by {m} and remainder {s} when divided by {d}. What is the number?", [f"Numbers in the range with remainder {s} on division by {d}: {', '.join(map(str, l1))}.", "Their remainders on division by " + str(m) + ": " + ", ".join(f"{y}->{y % m}" for y in l1) + ".", f"Only {x} leaves {r}."], x)
    # cryptarithm: AB + BA style
    a, b = rint(1, 9), rint(1, 9)
    if a <= b: return None
    k2 = rint(0, 1)
    if k2: return row("digit_puzzle", "integer", f"A and B are digits with A greater than B. The two-digit numbers AB and BA add up to {11 * (a + b)}, and AB - BA = {9 * (a - b)}. What is the number AB?", [f"AB + BA = 11(A + B), so A + B = {a + b}.", f"AB - BA = 9(A - B), so A - B = {a - b}.", f"A = {a}, B = {b}, so AB = {a}{b}."], 10 * a + b)
    c = rint(1, 9)
    s = 10 * a + c + 10 * c + b
    # a c + c b : solve c
    sol = [y for y in range(1, 10) if 10 * a + y + 10 * y + b == s]
    return row("digit_puzzle", "integer", f"In the addition {a}X + X{b} = {s}, X stands for the same digit in both places. What digit is X?", [f"{a}X = {10 * a} + X and X{b} = 10X + {b}.", f"11X + {10 * a + b} = {s}, so 11X = {s - 10 * a - b} and X = {c}."], c)


def mastermind():
    code = random.sample(range(0, 10), 3)
    def fb(g, c=None):
        c = c or code
        w = sum(a == b for a, b in zip(g, c))
        return w, len(set(g) & set(c)) - w
    G = []
    W = list(itertools.permutations(range(10), 3))
    n0 = len(W)
    for _ in range(40):
        g = random.sample(range(10), 3)
        f = fb(g)
        if f == (3, 0): continue
        W2 = [w for w in W if fb(g, w) == f]
        if len(W2) < len(W) * .8: G.append((g, f)); W = W2
        if len(W) == 1: break
    if len(W) != 1 or len(G) > 6: return None
    def d(f):
        w, m = f
        if w == m == 0: return "no digit is correct"
        p = []
        if w: p.append(f"{NUM[w]} digit{'s are' if w > 1 else ' is'} correct and in the right place")
        if m: p.append(f"{NUM[m]} digit{'s are' if m > 1 else ' is'} correct but in the wrong place")
        return " and ".join(p)
    G.sort(key=lambda t: sum(t[1]))
    q = "A lock has a 3-digit code with three different digits. Clues:\n" + "\n".join(f"{' '.join(map(str, g))}: {d(f)}." for g, f in G) + "\nWhat is the code?"
    W, S = list(itertools.permutations(range(10), 3)), []
    for g, f in G:
        W = [w for w in W if fb(g, w) == f]
        ds = sorted(set(sum(W, ())))
        t = "".join(map(str, g))
        if len(W) <= 6: S.append(f"{t} ({f[0]} placed, {f[1]} misplaced): remaining codes {', '.join(''.join(map(str, w)) for w in W)}.")
        elif f == (0, 0): S.append(f"{t}: none of these digits is in the code.")
        else: S.append(f"{t} ({f[0]} placed, {f[1]} misplaced): possible digits by place: " + "; ".join("{" + ",".join(map(str, sorted({w[i] for w in W}))) + "}" for i in range(3)) + ".")
    c = "".join(map(str, code))
    return row("lock_code", "sequence", q, S + [f"The code is {c}."], c, "Answer with just the three digits, no spaces.")


# ================================================================ everyday arithmetic reasoning
def words():
    k = rint(0, 11)
    a, b = names(2)
    if k == 0:
        l, s1 = rint(8, 40) * 10, pick([36, 45, 54, 60, 72, 90, 108])
        p = rint(0, 30) * 10
        v = Fraction(s1 * 5, 18)
        t = Fraction(l + p) / v
        return row("trains", "decimal", f"A train {l} m long runs at {s1} km/h. How many seconds does it take to pass {'a pole' if p == 0 else f'a platform {p} m long'}?", [f"Speed = {s1} x 5/18 = {num(v)} m/s.", f"Distance = {l}{f' + {p}' if p else ''} = {l + p} m.", f"Time = {l + p}/{num(v)} = {num(t)} s."], num(t))
    if k == 1:
        x, y = random.sample([4, 5, 6, 8, 10, 12, 15, 20], 2)
        o = pick([12, 15, 20, 24, 30, 40])
        r = Fraction(1, x) + Fraction(1, y) - Fraction(1, o)
        if r <= 0: return None
        return row("pipes", "decimal", f"Two pipes fill a tank in {x} and {y} hours, and a drain empties it in {o} hours. If all three are open, how many hours does it take to fill the empty tank?", [f"Net rate = 1/{x} + 1/{y} - 1/{o} = {r} per hour.", f"Time = 1/({r}) = {num(1 / r)} hours."], num(1 / r))
    if k == 2:
        s, c = rint(8, 25), rint(1, 7); D = (s * s - c * c) * pick([1, 2])
        t = Fraction(D, s + c) + Fraction(D, s - c)
        return row("boats", "decimal", f"A boat's speed in still water is {s} km/h and the stream flows at {c} km/h. How many hours does a trip of {D} km downstream and back take?", [f"Downstream {s + c} km/h: {D}/{s + c} = {num(Fraction(D, s + c))} h.", f"Upstream {s - c} km/h: {D}/{s - c} = {num(Fraction(D, s - c))} h.", f"Total = {num(t)} h."], num(t))
    if k == 3:
        x, y = random.sample([4, 6, 8, 9, 10, 12, 15, 18, 20, 24], 2)
        z = pick([5, 6, 10, 12, 16])
        l = math.lcm(x, y, z)
        t = rint(6, 10) * 60
        if l > 300: return None
        return row("bells", "time", f"Three bells ring at intervals of {x}, {y} and {z} minutes. They ring together at {hm(t)}. When do they next ring together?", [f"LCM({x}, {y}, {z}) = {l} minutes.", f"{hm(t)} + {l // 60} h {l % 60} min = {hm(t + l)}."], hm(t + l))
    if k == 4:
        r, b2, g = rint(1, 8), rint(1, 8), rint(1, 8)
        n = r + b2 + g
        if random.random() < .5:
            p = Fraction(r, n)
            return row("probability", "decimal", f"A bag holds {r} red, {b2} blue and {g} green marbles. One marble is drawn at random. What is the probability that it is red, as a decimal?", [f"Total = {n}.", f"{r}/{n} = {num(p)}."], num(p))
        if r < 2: return None
        p = Fraction(r * (r - 1), n * (n - 1))
        return row("probability", "decimal", f"A bag holds {r} red, {b2} blue and {g} green marbles. Two marbles are drawn at random without replacement. What is the probability that both are red, as a decimal?", [f"Total = {n}.", f"{r}/{n} x {r - 1}/{n - 1} = {r * (r - 1)}/{n * (n - 1)} = {num(p)}."], num(p))
    if k == 5:
        o = rint(5, 40); S, q = [f"Start: {o}."], []
        x = o
        for _ in range(rint(3, 5)):
            u, d = rint(0, 12), rint(0, min(x, 12)); y = x; x = x - d + u
            q.append(f"{d} get off and {u} get on"); S.append(f"{y} - {d} + {u} = {x}.")
        return row("bus_passengers", "integer", f"A bus leaves the depot with {o} passengers. At the following stops, in order: " + "; ".join(q) + ". How many passengers are on the bus now?", S, x)
    if k == 6:
        off = {"London": 0, "Paris": 60, "Cairo": 120, "Dubai": 240, "Delhi": 330, "Dhaka": 360, "Bangkok": 420, "Singapore": 480, "Tokyo": 540, "New York": -300}
        p, q = random.sample(list(off), 2)
        t = rint(0, 95) * 15; d = off[q] - off[p]
        dur = rint(2, 28) * 15 if random.random() < .5 else 0
        w = "ahead of" if d > 0 else "behind"
        r = (t + dur + d) % 1440
        qh = f"{q} time is {abs(d) // 60} hours" + (f" {abs(d) % 60} minutes" if d % 60 else "") + f" {w} {p} time. "
        S = ([f"Arrival in {p} time: {hm(t)} + {dur // 60} h {dur % 60} min = {hm(t + dur)}."] if dur else []) + [f"Convert: {hm(t + dur)} {'+' if d > 0 else '-'} {abs(d) // 60} h {abs(d) % 60} min = {hm(r)}."]
        return row("time_zones", "time", qh + (f"A flight leaves {p} at {hm(t)} local time and takes {dur // 60} hours {dur % 60} minutes. What is the local time in {q} when it lands?" if dur else f"When it is {hm(t)} in {p}, what time is it in {q}?"), S, hm(r))
    if k == 7:
        n = rint(3, 5); v = [rint(5, 60) for _ in range(n)]
        if (sum(v)) % n: return None
        av = sum(v) // n
        return row("missing_average", "integer", f"The average of {n} numbers is {av}. {NUM[n - 1].capitalize()} of them are {join(v[:-1])}. What is the remaining number?", [f"Total = {n} x {av} = {n * av}.", f"Known sum = {sum(v[:-1])}.", f"Remaining = {n * av} - {sum(v[:-1])} = {v[-1]}."], v[-1])
    if k == 8:
        c = {"pen": rint(3, 30), "notebook": rint(10, 60)}
        p, q, r, s = rint(1, 5), rint(1, 5), rint(1, 5), rint(1, 5)
        D = p * s - q * r
        if D == 0: return None
        x, y = c["pen"], c["notebook"]
        e1, e2 = p * x + q * y, r * x + s * y
        pl = lambda n, w: f"{n} {w}{'s' if n > 1 else ''}"
        return row("simultaneous", "integer", f"{pl(p, 'pen')} and {pl(q, 'notebook')} cost ₹{e1}. {pl(r, 'pen')} and {pl(s, 'notebook')} cost ₹{e2}. What does one notebook cost in rupees?", [f"{p}P + {q}N = {e1} and {r}P + {s}N = {e2}.", f"Multiply the first by {r} and the second by {p}: {q * r}N + {p * r}P = {e1 * r}; {p * s}N + {p * r}P = {e2 * p}.", f"Subtract: {D}N = {e2 * p - e1 * r}, so N = {y}."], y)
    if k == 9:
        A, B = rint(8, 40), rint(2, 12); n = rint(1, 20)
        m = pick([2, 3, 4])
        x = rint(2, 15); f = m * x; g = rint(1, 10)       # father f now = m * son now ; ask when k times
        t = f - 2 * x
        if t <= 0: return None
        return row("ages", "integer", f"{a} is {m} times as old as {b}, who is {x}. In how many years will {a} be exactly twice as old as {b}?", [f"{a} is {m} x {x} = {f}.", f"{f} + t = 2({x} + t), so t = {f} - {2 * x} = {t}."], t)
    if k == 10:
        S = [rint(1, 9) * 5 for _ in range(3)]
        d = [(a, rint(3, 9)), (b, rint(3, 9))]
        n1, n2, w1, w2 = rint(3, 12), rint(3, 12), rint(2, 9), rint(2, 9)
        return row("wages", "integer", f"{n1} workers can build a wall in {w1 * n2} days. How many days would {n2} workers need, working at the same rate?", [f"Work = {n1} x {w1 * n2} = {n1 * w1 * n2} worker-days.", f"{n1 * w1 * n2}/{n2} = {n1 * w1} days."], n1 * w1)
    n = rint(4, 11); X = [rint(0, 1) for _ in range(n)]; X[0] = 1
    v = int("".join(map(str, X)), 2)
    if random.random() < .5: return row("binary", "integer", f"What is the binary number {''.join(map(str, X))} in decimal?", ["Add the powers of 2 for the 1s: " + " + ".join(str(2 ** (n - 1 - i)) for i, x in enumerate(X) if x) + f" = {v}."], v)
    S, y = [], v
    while y: S.append(f"{y} = 2 x {y // 2} + {y % 2}"); y //= 2
    b_ = "".join(map(str, X))
    return row("binary", "sequence", f"Write the decimal number {v} in binary.", S + [f"Read the remainders from last to first: {b_}."], b_)


def meeting():
    P = names(rint(3, 4))
    D = DAYS[:5]
    fr = {p: set(random.sample(D, rint(2, 4))) for p in P}
    c = set(D)
    for p in P: c &= fr[p]
    if len(c) != 1: return None
    d = c.pop()
    st, S, cur = [], [], D[:]
    for p in P:
        o = [x for x in D if x in fr[p]]
        n = [x for x in D if x not in fr[p]]
        st.append(f"{p} is free only on {join(o)}." if random.random() < .5 or not n else f"{p} is busy on {join(n)}.")
        cur = [x for x in cur if x in fr[p]]
        S.append(f"After {p}: possible days {join(cur)}.")
    return row("common_day", "day", "A group wants to meet on a weekday (Monday to Friday) when everyone is free. " + " ".join(st) + " On which day can they all meet?", S, d)


def points_table():
    n = 4
    T = random.sample(["Lions", "Tigers", "Eagles", "Sharks", "Wolves", "Bears"], n)
    w, d = 3, 1
    pt, q, S = {t: 0 for t in T}, [], []
    for a, b in itertools.combinations(T, 2):
        r = rint(0, 2)
        if r == 0: pt[a] += w; q.append(f"{a} beat {b}")
        elif r == 1: pt[b] += w; q.append(f"{b} beat {a}")
        else: pt[a] += d; pt[b] += d; q.append(f"{a} drew with {b}")
    random.shuffle(q)
    for t in T:
        W = sum(x.startswith(t + " beat") for x in q); R = sum("drew" in x and t in x for x in q)
        S.append(f"{t}: {W} win{'s' if W != 1 else ''}, {R} draw{'s' if R != 1 else ''} = {W * 3 + R} points.")
    o = sorted(T, key=lambda t: -pt[t])
    base = f"Four teams played each other once. A win gives 3 points, a draw 1 point and a loss 0. Results: " + "; ".join(q) + ". "
    if pt[o[0]] > pt[o[1]] and random.random() < .6: return row("points_table", "name", base + "Which team finished with the most points?", S + [f"The most points: {o[0]}."], o[0])
    t = pick(T)
    return row("points_table", "integer", base + f"How many points did the {t} get?", [s for s in S if s.startswith(t)], pt[t])


NOVEL = [ranking, ordering, race, race, knights, knights, culprit, syllogism, syllogism, conditional, lying_days, boxes, houses, houses, inequality, swaps, machine, josephus, stack_queue,
         grid_robot, register, string_ops, alphabet, odd_one, analogy, matrix, latin, magic, venn, operators, balance, dice, cube_paint, mirror, paths, shortest, counting, counting, digits, mastermind, words, words, meeting, points_table]
