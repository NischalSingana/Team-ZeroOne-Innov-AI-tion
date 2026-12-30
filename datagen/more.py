"""More puzzle families: question and verified answer only (no worked solution). The model finds its own reasoning.

Every answer is computed exactly (brute force, search or a closed form that is checked by the generator itself).
"""
import collections
import datetime
import heapq
import itertools
import math
from fractions import Fraction as Fr

from .common import *  # noqa: F401,F403
from .common import ALL, DAYS, HINT, NUM, ORD, hm, join, names, nth, num, pick, random, rint

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WORDS = ("APPLE BREAD CHAIR DANCE EAGLE FLAME GRAPE HOUSE INDIA JUICE KNIFE LEMON MANGO NIGHT OCEAN PIANO QUEEN RIVER SNAKE TIGER UNCLE VOICE WATER YACHT ZEBRA CASTLE DRAGON ENGINE FLOWER GARDEN HAMMER ISLAND JACKET KITTEN "
         "LADDER MARKET NATURE ORANGE PENCIL RABBIT SILVER TEMPLE VIOLIN WINDOW YELLOW BALLOON CAPTAIN DIAMOND ELEMENT FREEDOM GRAVITY HARVEST JOURNEY KINGDOM LIBRARY MONSOON NETWORK PYRAMID RAINBOW SCIENCE THUNDER VILLAGE").split()
THINGS = "apples oranges mangoes marbles pencils stickers coins books cards stamps".split()


def R(fam, t, q, a, d=2, hint=None):
    return dict(family=fam, difficulty=d, answer_type=t, question=f"{q} {hint or HINT[t]}", answer=str(a), solution="")


# ---------------------------------------------------------------- search problems
def water_jugs():
    a, b = sorted(random.sample(range(3, 14), 2))
    g = rint(1, b - 1)
    if g in (a, b):
        return None
    seen, dq = {(0, 0): 0}, collections.deque([(0, 0)])
    while dq:
        x, y = dq.popleft()
        if g in (x, y):
            n = seen[(x, y)]
            if n > 9:
                return None
            return R("water_jugs", "integer", f"You have two empty jugs, one holding {a} litres and the other {b} litres, and an unlimited supply of water. There are no markings on the jugs. In one step you may fill a jug completely, empty a jug completely, or pour from one jug into the other "
                     f"until the first is empty or the second is full. What is the minimum number of steps needed to have exactly {g} litre{'s' if g > 1 else ''} in one of the jugs?", n, 2 + (n > 4))
        p, r = min(x, b - y), min(y, a - x)
        for s in ((a, y), (x, b), (0, y), (x, 0), (x - p, y + p), (x + r, y - r)):
            if s not in seen:
                seen[s] = seen[(x, y)] + 1
                dq.append(s)
    return None


def bridge_torch():
    k = rint(3, 5)
    t = sorted(random.sample(range(1, 16), k))
    best, h = {}, [(0, tuple(t), 0)]
    while h:
        c, left, side = heapq.heappop(h)
        if (left, side) in best:
            continue
        best[(left, side)] = c
        if not left:
            break
        if side == 0:
            for g in list(itertools.combinations(left, 2)) + ([(left[0],)] if len(left) == 1 else []):
                heapq.heappush(h, (c + max(g), tuple(x for x in left if x not in g), 1))
        else:
            for x in t:
                if x not in left:
                    heapq.heappush(h, (c + x, tuple(sorted(left + (x,))), 0))
    n = names(k)
    return R("bridge_torch", "integer", f"{NUM[k].capitalize()} people, {join(n)}, must cross a narrow bridge at night. They have one torch, at most two people can be on the bridge at a time, and anyone crossing must carry or walk with the torch. "
             + "; ".join(f"{p} takes {x} minute{'s' if x > 1 else ''}" for p, x in zip(n, random.sample(t, k))) + " to cross. A pair walks at the slower person's pace. What is the shortest total time, in minutes, for everyone to get across?", c, 3)


def knight_moves():
    n = 8
    f = lambda s: "abcdefgh"[s[0]] + str(s[1] + 1)
    a, b = (rint(0, 7), rint(0, 7)), (rint(0, 7), rint(0, 7))
    kind = pick(["dist", "dist", "count", "queen", "bishop"])
    J = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    inb = lambda x, y: 0 <= x < n and 0 <= y < n
    if kind == "count":
        return R("chess", "integer", f"A knight stands on square {f(a)} of an otherwise empty 8 x 8 chessboard. To how many different squares can it move in one move?", sum(inb(a[0] + i, a[1] + j) for i, j in J), 1)
    if kind in ("queen", "bishop"):
        D = [(1, 1), (1, -1), (-1, 1), (-1, -1)] + ([(1, 0), (-1, 0), (0, 1), (0, -1)] if kind == "queen" else [])
        c = 0
        for i, j in D:
            x, y = a[0] + i, a[1] + j
            while inb(x, y):
                c, x, y = c + 1, x + i, y + j
        return R("chess", "integer", f"A {kind} stands on square {f(a)} of an otherwise empty 8 x 8 chessboard. To how many different squares can it move in one move?", c, 2)
    if a == b:
        return None
    seen, dq = {a: 0}, collections.deque([a])
    while b not in seen:
        x = dq.popleft()
        for i, j in J:
            y = (x[0] + i, x[1] + j)
            if inb(*y) and y not in seen:
                seen[y] = seen[x] + 1
                dq.append(y)
    return R("chess", "integer", f"What is the minimum number of moves a knight needs to go from square {f(a)} to square {f(b)} on an empty 8 x 8 chessboard?", seen[b], 3)


def take_game():
    n, k = rint(9, 60), rint(2, 6)
    who = names(2)
    last_wins = random.random() < .6
    win = [not last_wins]                                             # win[i]: the player to move wins with i left
    for i in range(1, n + 1):
        win.append(any(not win[i - j] for j in range(1, min(k, i) + 1)))
    base = f"{who[0]} and {who[1]} play a game with a pile of {n} stones. They take turns, {who[0]} first, and on each turn a player removes at least 1 and at most {k} stones. The player who takes the last stone {'wins' if last_wins else 'loses'}. Both play perfectly. "
    if win[n] and random.random() < .6:
        m = [j for j in range(1, min(k, n) + 1) if not win[n - j]]
        if len(m) == 1:
            return R("take_game", "integer", base + f"How many stones must {who[0]} take on the first turn to be sure of winning?", m[0], 3)
    return R("take_game", "name", base + "Who wins?", who[0] if win[n] else who[1], 2)


def coin_change():
    c = sorted(random.sample([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25], rint(3, 4)))
    t = rint(11, 60)
    if pick([0, 1]):
        d = [0] + [10 ** 6] * t
        for i in range(1, t + 1):
            d[i] = min([d[i - x] + 1 for x in c if x <= i] + [10 ** 6])
        if d[t] > 20:
            return None
        return R("coin_change", "integer", f"A country has coins worth {join(c)} units only. What is the smallest number of coins that add up to exactly {t} units? Any coin may be used more than once.", d[t], 3)
    c, t = c[:3], rint(8, 28)
    w = [1] + [0] * t
    for x in c:
        for i in range(x, t + 1):
            w[i] += w[i - x]
    if not 1 <= w[t] <= 30:
        return None
    return R("coin_change", "integer", f"In how many different ways can you pay exactly {t} units using coins worth {join(c)} units? The order of the coins does not matter and each coin may be used any number of times, including zero.", w[t], 3)


def knapsack():
    k = rint(4, 6)
    it = random.sample("lamp radio clock tent rope camera stove blanket map torch bottle flute".split(), k)
    w, v = [rint(1, 9) for _ in it], [rint(2, 30) for _ in it]
    cap = rint(max(w) + 1, max(max(w) + 2, sum(w) - 3))
    best = max((sum(v[i] for i in s), s) for r in range(k + 1) for s in itertools.combinations(range(k), r) if sum(w[i] for i in s) <= cap)[0]
    return R("knapsack", "integer", f"A hiker can carry at most {cap} kg. The available items are: " + "; ".join(f"{a} ({x} kg, value {y})" for a, x, y in zip(it, w, v)) + ". Each item can be taken at most once and cannot be split. What is the largest total value the hiker can carry?", best, 3)


def project_time():
    k = rint(4, 7)
    T = list(ALPHA[:k])
    d = {t: rint(1, 9) for t in T}
    pre = {t: sorted(random.sample(T[:i], min(i, rint(0, 2)))) for i, t in enumerate(T)}
    e = {}
    for t in T:
        e[t] = d[t] + max([e[p] for p in pre[t]] or [0])
    q = f"A project has {NUM[k]} tasks. " + " ".join(f"Task {t} takes {d[t]} day{'s' if d[t] > 1 else ''}" + (f" and can start only after {join('task ' + p for p in pre[t])} {'is' if len(pre[t]) == 1 else 'are'} finished." if pre[t] else " and can start at once.") for t in T)
    if pick([0, 1, 1]):
        return R("project_time", "integer", q + " Any number of tasks can run at the same time. What is the minimum number of days needed to finish the whole project?", max(e.values()), 3)
    t = pick(T[2:])
    return R("project_time", "integer", q + f" Any number of tasks can run at the same time. After how many days, at the earliest, can task {t} be finished?", e[t], 3)


def meeting_rooms():
    k = rint(4, 7)
    m = [(s, s + pick([30, 45, 60, 75, 90, 120])) for s in (540 + 15 * rint(0, 24) for _ in range(k))]
    c = max(sum(a <= t < b for a, b in m) for t, _ in m)
    return R("meeting_rooms", "integer", f"The following meetings are planned on one day: " + "; ".join(f"{hm(a)} to {hm(b)}" for a, b in m) + ". A room can be used again as soon as a meeting in it ends. What is the minimum number of rooms needed?", c, 2)


def free_slot():
    n = names(3)
    busy = {}
    for p in n:
        b, t = [], 540
        while t < 1020:
            t += 30 * rint(0, 3)
            e = t + 30 * rint(1, 4)
            if e > 1020:
                break
            b.append((t, e))
            t = e + 30
        busy[p] = b
    L = pick([30, 60])
    free = [t for t in range(540, 1020 - L + 1, 30) if all(e <= t or s >= t + L for b in busy.values() for s, e in b)]
    if not free or not all(busy.values()):
        return None
    return R("free_slot", "time", f"{join(n)} want to meet for {L} minutes between 09:00 and 17:00. " + " ".join(f"{p} is busy " + join(f"from {hm(s)} to {hm(e)}" for s, e in busy[p]) + "." for p in n)
             + " Meetings can start only on the hour or the half hour. What is the earliest time at which all three can start?", hm(free[0]), 3)


def rumour():
    k = rint(6, 9)
    n = names(k)
    E = set()
    for i in range(1, k):
        E.add((rint(0, i - 1), i))
    for _ in range(rint(0, 3)):
        a, b = sorted(random.sample(range(k), 2))
        E.add((a, b))
    s = rint(0, k - 1)
    dist, dq = {s: 0}, collections.deque([s])
    while dq:
        x = dq.popleft()
        for a, b in E:
            y = b if a == x else a if b == x else None
            if y is not None and y not in dist:
                dist[y] = dist[x] + 1
                dq.append(y)
    E = [random.sample(e, 2) for e in E]
    random.shuffle(E)
    q = f"In a group of {NUM[k]} people, these pairs are friends: " + "; ".join(f"{n[a]} and {n[b]}" for a, b in E) + f". On day 0 only {n[s]} knows a secret. Each day, everyone who knows it tells all of their friends, who can pass it on from the next day. "
    if pick([0, 1]):
        return R("rumour", "integer", q + "On which day does the last person learn the secret? Give the day number.", max(dist.values()), 3, "Answer with just the integer.")
    d = rint(1, max(dist.values()))
    return R("rumour", "integer", q + f"How many people, including {n[s]}, know the secret at the end of day {d}?", sum(v <= d for v in dist.values()), 3)


def route_count():
    k = rint(5, 7)
    N = list(ALPHA[:k])
    E = [(N[i], N[j]) for i in range(k) for j in range(i + 1, k) if random.random() < .5]
    w = {N[0]: 1}
    for x in N[1:]:
        w[x] = sum(w[a] for a, b in E if b == x)
    if not 2 <= w[N[-1]] <= 20:
        return None
    random.shuffle(E)
    return R("route_count", "integer", f"One-way roads connect towns {join(N)}: " + ", ".join(f"{a} to {b}" for a, b in E) + f". How many different routes lead from {N[0]} to {N[-1]}?", w[N[-1]], 3)


def map_colour():
    k = rint(4, 6)
    N = list(ALPHA[:k])
    E = [(a, b) for a, b in itertools.combinations(N, 2) if random.random() < .55]
    if len(E) < k - 1:
        return None
    for c in range(1, k + 1):
        w = sum(all(z[N.index(a)] != z[N.index(b)] for a, b in E) for z in itertools.product(range(c), repeat=k))
        if w:
            break
    return R("map_colour", "integer", f"A map has {NUM[k]} regions, {join(N)}. These pairs of regions share a border: " + ", ".join("-".join(e) for e in E) + ". Regions that share a border must have different colours. What is the minimum number of colours needed?", c, 3)


def sudoku4():
    def fill():
        while True:
            r = [random.sample(range(1, 5), 4) for _ in range(4)]
            if all(len({r[i][j] for i in range(4)}) == 4 for j in range(4)) and all(len({r[a + i][b + j] for i in (0, 1) for j in (0, 1)}) == 4 for a in (0, 2) for b in (0, 2)):
                return r
    ALLG = _grids()
    g = pick(ALLG)
    cells = [(i, j) for i in range(4) for j in range(4)]
    random.shuffle(cells)
    keep = list(cells)
    for c in cells:
        t = [x for x in keep if x != c]
        if sum(all(h[i][j] == g[i][j] for i, j in t) for h in ALLG) == 1:
            keep = t
    extra = [c for c in cells if c not in keep]
    keep += extra[:rint(0, 3)]
    ask = pick([c for c in cells if c not in keep])
    q = "\n".join(" ".join(str(g[i][j]) if (i, j) in keep else "?" for j in range(4)) for i in range(4))
    return R("mini_sudoku", "integer", f"In this 4 x 4 grid, every row, every column and each of the four 2 x 2 corner blocks must contain the numbers 1, 2, 3 and 4 exactly once.\n{q}\nWhich number belongs in row {ask[0] + 1}, column {ask[1] + 1}?", g[ask[0]][ask[1]], 3)


_G = []


def _grids():
    if not _G:
        P = list(itertools.permutations(range(1, 5)))
        for a in P:
            for b in P:
                if any(x == y for x, y in zip(a, b)) or len({a[0], a[1], b[0], b[1]}) < 4:
                    continue
                for c in P:
                    if any(z in (x, y) for x, y, z in zip(a, b, c)):
                        continue
                    d = tuple(10 - x - y - z for x, y, z in zip(a, b, c))
                    if sorted(d) == [1, 2, 3, 4] and len({c[0], c[1], d[0], d[1]}) == 4:
                        _G.append((a, b, c, d))
    return _G


def cryptarithm():
    kind = pick(["add", "add", "mul"])
    L = random.sample(ALPHA, 4)
    if kind == "add":
        pat = pick(["AB+BA=CBC", "AB+AB=CA", "AA+BB=CBC", "AB+CB=BA", "AB+A=CA", "ABA+BAB=CCC", "AB+BC=CA", "AAA+B=BCCC", "AB+BB=CCA"])
        f = lambda s, m: int("".join(str(m[c]) for c in s))
        l, r = pat.split("=")
        x, y = l.split("+")
        V = sorted(set(pat) & set("ABC"))
        sol = [m for p in itertools.permutations(range(10), len(V)) for m in [dict(zip(V, p))] if all(m[s[0]] for s in (x, y, r)) and f(x, m) + f(y, m) == f(r, m)]
        op, z = "+", y
    else:
        k = rint(2, 9)
        pat = pick(["AB=CA", "AB=CB", "AB=CBA", "AB=BA", "ABC=CAB"])
        f = lambda s, m: int("".join(str(m[c]) for c in s))
        x, r = pat.split("=")
        V = sorted(set(pat) & set("ABC"))
        sol = [m for p in itertools.permutations(range(10), len(V)) for m in [dict(zip(V, p))] if m[x[0]] and m[r[0]] and f(x, m) * k == f(r, m)]
        op, z = "x", str(k)
    v = pick(V)
    vals = {m[v] for m in sol}
    if len(vals) != 1:
        return None
    mp = dict(zip("ABC", L))
    t = lambda s: "".join(mp.get(c, c) for c in s)
    return R("cryptarithm", "integer", f"In the sum below, each letter stands for a single digit, different letters stand for different digits, and no number starts with 0.\n{t(x)} {op} {t(z)} = {t(r)}\nWhich digit does {mp[v]} stand for?", vals.pop(), 3)


def missing_digit():
    if pick([0, 1]):
        d = pick([3, 9, 11, 4, 8, 6])
        s = [str(rint(1, 9))] + [str(rint(0, 9)) for _ in range(rint(3, 5))]
        i = rint(1, len(s) - 1)
        ok = [x for x in range(10) if int("".join(s[:i] + [str(x)] + s[i + 1:])) % d == 0]
        if len(ok) != 1:
            return None
        return R("missing_digit", "integer", f"The number {''.join(s[:i])}*{''.join(s[i + 1:])} is divisible by {d}, where * stands for one missing digit. Which digit is it?", ok[0], 2)
    a, b = rint(12, 98), rint(3, 9)
    p = a * b
    A, Q = str(a), str(p)
    i = rint(0, len(Q) - 1)
    ok = {(x, y) for x in range(10) for y in range(10) if (y or i) and int(str(a)[0] + str(x)) * b == int(Q[:i] + str(y) + Q[i + 1:])}
    if len(ok) != 1:
        return None
    x, y = ok.pop()
    w = pick([0, 1])
    return R("missing_digit", "integer", f"In the multiplication {A[0]}# x {b} = {Q[:i]}*{Q[i + 1:]}, the symbols # and * each stand for one digit. Which digit does {'#*'[w]} stand for?", (x, y)[w], 3)


# ---------------------------------------------------------------- step-by-step simulation
def list_ops():
    k = rint(5, 7)
    kind = pick(["num", "let"])
    x = random.sample(range(1, 60), k) if kind == "num" else random.sample(ALPHA, k)
    y, T = list(x), []
    for _ in range(rint(3, 6)):
        o = pick(["rev", "rot", "swap", "del", "mv", "revk", "dup"])
        n = len(y)
        if o == "rev":
            y = y[::-1]; T.append("reverse the whole list")
        elif o == "rot":
            r = rint(1, 3); y = y[r:] + y[:r]; T.append(f"move the first {'item' if r == 1 else str(r) + ' items'} to the end, keeping their order")
        elif o == "swap":
            i, j = sorted(random.sample(range(n), 2)); y[i], y[j] = y[j], y[i]; T.append(f"swap the items in positions {i + 1} and {j + 1}")
        elif o == "del" and n > 4:
            i = rint(0, n - 1); y.pop(i); T.append(f"delete the item in position {i + 1}")
        elif o == "mv":
            y = [y[-1]] + y[:-1]; T.append("move the last item to the front")
        elif o == "revk":
            r = rint(2, n - 1); y = y[:r][::-1] + y[r:]; T.append(f"reverse the order of the first {r} items")
    if len(T) < 3:
        return None
    p = rint(1, len(y))
    q = f"Start with the list {', '.join(map(str, x))}. Do the following in order: " + "; ".join(T) + f". Which item is in position {p} at the end? Positions are counted from the left, starting at 1."
    return R("list_ops", "integer" if kind == "num" else "word", q, y[p - 1], 3, None if kind == "num" else "Answer with just the letter.")


def robot_program():
    x, y, h = 0, 0, rint(0, 3)
    H = ["North", "East", "South", "West"]
    T, prog = [], []
    for _ in range(rint(2, 4)):
        prog.append(pick([("F", rint(1, 9)), ("L", 0), ("R", 0), ("F", rint(1, 9))]))
    rep = rint(2, 4)
    s = h
    for _ in range(rep):
        for o, n in prog:
            if o == "F":
                x, y = x + n * (0, 1, 0, -1)[h], y + n * (1, 0, -1, 0)[h]
            else:
                h = (h + (1 if o == "R" else 3)) % 4
    P = "; ".join({"F": f"move forward {n} step{'s' if n > 1 else ''}", "L": "turn left", "R": "turn right"}[o] for o, n in prog)
    if not any(o == "F" for o, _ in prog):
        return None
    q = f"A robot at the origin faces {H[s]}. It repeats this block {NUM[rep]} times: {P}. "
    k = pick(["dir", "dist", "man"])
    if k == "dir":
        return R("robot_program", "direction", q + "Which direction does it face at the end?", H[h], 2)
    if k == "man":
        return R("robot_program", "integer", q + "How many steps is it from the origin at the end, if it can only walk along the north-south and east-west lines?", abs(x) + abs(y), 3)
    d = math.isqrt(x * x + y * y)
    if d * d != x * x + y * y:
        return None
    return R("robot_program", "integer", q + "What is its straight-line distance from the origin at the end, in steps?", d, 3)


def cards():
    k = rint(6, 9)
    c = random.sample(range(1, 40), k)
    y, T = list(c), []
    for _ in range(rint(2, 4)):
        o = pick(["cut", "top", "deal", "rev"])
        n = len(y)
        if o == "cut":
            r = rint(1, n - 1); y = y[r:] + y[:r]; T.append(f"take the top {r} card{'s' if r > 1 else ''} together and put {'them' if r > 1 else 'it'} under the pile without changing their order")
        elif o == "top":
            y = y[1:]; T.append("throw away the top card")
        elif o == "deal":
            y = y[::-1]; T.append("deal the cards one by one onto the table to make a new pile, so that the old top card ends up at the bottom")
        elif o == "rev":
            r = rint(2, n - 1); y = y[:r][::-1] + y[r:]; T.append(f"reverse the order of the top {r} cards")
    p = rint(1, len(y))
    return R("card_pile", "integer", f"A pile of cards, listed from top to bottom, shows the numbers {', '.join(map(str, c))}. Do these steps in order: " + "; ".join(T) + f". What number is on the {ORD[p]} card from the top?", y[p - 1], 3)


def lift():
    f, T = rint(3, 15), []
    s, v = f, 0
    for _ in range(rint(3, 6)):
        d = rint(1, 9) * pick([1, -1])
        if not 0 <= f + d <= 20:
            continue
        f, v = f + d, v + abs(d)
        T.append(f"{'up' if d > 0 else 'down'} {abs(d)}")
    if len(T) < 3:
        return None
    if pick([0, 1]):
        return R("lift", "integer", f"A lift starts at floor {s}. It goes {', then '.join(T)} floors. On which floor is it now?", f, 1)
    p = names(1)[0]
    return R("lift", "integer", f"{p} got into a lift, which then went {', then '.join(T)} floors. {p} got out on floor {f}. On which floor did {p} get in?", s, 2)


def cycle_state():
    c = random.sample("red green blue yellow white purple".split(), rint(3, 5))
    d = [rint(2, 12) for _ in c]
    t, s = rint(40, 400), sum(d)
    r = t % s
    for a, b in zip(c, d):
        if r < b:
            break
        r -= b
    if r == 0:
        return None
    return R("cycle_state", "word", "A sign repeats the same cycle of colours: " + ", then ".join(f"{a} for {b} seconds" for a, b in zip(c, d)) + f", and so on from the start. It has just turned {c[0]}. What colour does it show {t} seconds from now?", a, 2)


def gears():
    k = rint(3, 6)
    t = [pick([8, 10, 12, 15, 16, 18, 20, 24, 30, 36, 40]) for _ in range(k)]
    if pick([0, 1]):
        a = pick(["clockwise", "anticlockwise"])
        b = a if k % 2 else ({"clockwise", "anticlockwise"} - {a}).pop()
        return R("gears", "word", f"{NUM[k].capitalize()} gears are placed in a line so that each one meshes with the next. The first gear turns {a}. In which direction does the last gear turn?", b, 1, "Answer with just one word: clockwise or anticlockwise.")
    n = rint(2, 12)
    r = Fr(n * t[0], t[-1])
    if r.denominator != 1:
        return None
    return R("gears", "integer", f"Gears with {join(t)} teeth are placed in a line in this order, each meshing with the next. The first gear makes {n} full turns. How many full turns does the last gear make?", r, 3)


def brackets():
    kind = pick(["min", "depth"])
    n = rint(6, 12)
    s = [pick("()") for _ in range(n)]
    if kind == "min":
        o = m = 0
        for c in s:
            o += 1 if c == "(" else -1
            if o < 0:
                o, m = 0, m + 1
        return R("brackets", "integer", f"A bracket string is balanced if every '(' has a matching ')' after it. What is the minimum number of brackets that must be added to {''.join(s)} to make it balanced?", o + m, 2)
    o, b = 0, []
    while len(b) < n:
        if o == 0 or (random.random() < .55 and o < n - len(b)):
            b.append("("); o += 1
        else:
            b.append(")"); o -= 1
        if len(b) + o >= n:
            b += ")" * o
            break
    d = m = 0
    for c in b:
        d += 1 if c == "(" else -1
        m = max(m, d)
    return R("brackets", "integer", f"In a balanced bracket string, the depth at a point is the number of brackets that are open there. What is the maximum depth of {''.join(b)}?", m, 1)


def turn_degrees():
    D = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
    h = s = rint(0, 7)
    T = []
    for _ in range(rint(3, 5)):
        a, c = 45 * rint(1, 6), pick([1, -1])
        h = (h + c * a // 45) % 8
        T.append(f"{a} degrees {'clockwise' if c > 0 else 'anticlockwise'}")
    p = names(1)[0]
    if pick([0, 1, 1]):
        return R("turn_degrees", "direction", f"{p} faces {D[s]}, then turns {', then '.join(T)}. Which direction does {p} face now?", D[h], 2)
    return R("turn_degrees", "direction", f"{p} turns {', then '.join(T)}, and now faces {D[h]}. Which direction did {p} face at the start?", D[s], 3)


def automaton():
    S = list("PQRS")[:rint(3, 4)]
    m = {(s, c): pick(S) for s in S for c in "01"}
    w = "".join(pick("01") for _ in range(rint(5, 9)))
    c = S[0]
    for z in w:
        c = m[(c, z)]
    return R("state_machine", "word", f"A machine has states {join(S)} and starts in state {S[0]}. " + " ".join(f"In state {s}, reading 0 moves it to {m[(s, '0')]} and reading 1 moves it to {m[(s, '1')]}." for s in S) + f" It reads the digits {w} from left to right. In which state does it end?", c, 3, "Answer with just the letter of the state.")


def lockers():
    n, k = rint(20, 100), rint(3, 6)
    st = [0] * (n + 1)
    for p in range(1, k + 1):
        for i in range(p, n + 1, p):
            st[i] ^= 1
    if pick([0, 0, 1]):
        r = math.isqrt(n)
        return R("lockers", "integer", f"There are {n} closed lockers in a row, numbered 1 to {n}, and {n} students. Student 1 changes every locker (opens it if closed, closes it if open), student 2 changes every 2nd locker, student 3 every 3rd locker, and so on up to student {n}. How many lockers are open at the end?", r, 2)
    return R("lockers", "integer", f"There are {n} closed lockers in a row, numbered 1 to {n}. {NUM[k].capitalize()} students walk past in turn: student 1 changes every locker (opens it if closed, closes it if open), student 2 changes every 2nd locker, and so on up to student {k}, who changes every {nth(k)} locker. How many lockers are open at the end?", sum(st), 3)


def hourly_growth():
    a, b, t = rint(2, 9), pick([2, 2, 3]), rint(3, 8)
    n = a * b ** t
    w = {2: "doubles", 3: "triples"}[b]
    k = pick(["f", "b", "half"])
    if k == "f":
        return R("growth", "integer", f"The number of cells in a dish {w} every hour. There are {a} cells at the start. How many are there after {t} hours?", n, 1)
    if k == "b":
        return R("growth", "integer", f"The number of cells in a dish {w} every hour. After {t} hours there are {n} cells. How many were there at the start?", a, 2)
    T = rint(10, 60)
    j = rint(1, 3)
    return R("growth", "integer", f"A patch of weed {w} its area every day and covers a whole pond after exactly {T} days. After how many days did it cover 1/{b ** j} of the pond?", T - j, 2)


def boil_steps():
    k = rint(4, 6)
    n = names(k)
    m = {p: rint(4, 40) for p in n}
    s = dict(m)
    T = []
    for _ in range(rint(3, 5)):
        a, b = random.sample(n, 2)
        o = pick(["give", "half", "dbl"])
        if o == "give" and s[a] > 2:
            x = rint(1, s[a] - 1); s[a] -= x; s[b] += x; T.append(f"{a} gives {x} to {b}")
        elif o == "half" and s[a] % 2 == 0 and s[a]:
            x = s[a] // 2; s[a] -= x; s[b] += x; T.append(f"{a} gives half of what {a} has to {b}")
        elif o == "dbl" and s[a] > s[b] > 0:
            s[a] -= s[b]; s[b] *= 2; T.append(f"{a} gives {b} as many as {b} already has")
    if len(T) < 3:
        return None
    th = pick(THINGS)
    q = f"{join(n)} have " + join(str(m[p]) for p in n) + f" {th} respectively. Then, in this order: " + "; ".join(T) + ". "
    p = pick(n)
    if pick([0, 1, 1]):
        return R("transfers", "integer", q + f"How many {th} does {p} have at the end?", s[p], 3)
    v = sorted(s.values())
    if v[-1] == v[-2]:
        return None
    return R("transfers", "name", q + f"Who has the most {th} at the end?", max(s, key=s.get), 3)


# ---------------------------------------------------------------- logic
def one_false():
    k = rint(3, 5)
    n = names(k)
    o = random.sample(n, k)
    rk = {p: i for i, p in enumerate(o)}
    def st():
        a, b = random.sample(n, 2)
        z = pick(["gt", "gt", "pos", "last", "first"])
        if z == "gt":
            return f"{a} finished before {b}.", lambda r: r[a] < r[b]
        if z == "pos":
            i = rint(1, k)
            return f"{a} finished {ORD[i]}.", lambda r: r[a] == i - 1
        if z == "last":
            return f"{a} did not finish last.", lambda r: r[a] != k - 1
        return f"{a} did not finish first.", lambda r: r[a] != 0
    for _ in range(60):
        S = [st() for _ in range(k + 1)]
        if len({s for s, _ in S}) < k + 1 or sum(not f(rk) for _, f in S) != 1:
            continue
        sol = [r for p in itertools.permutations(range(k)) for r in [dict(zip(n, p))] if sum(not f(r) for _, f in S) == 1]
        w = {min(r, key=r.get) for r in sol}
        l = {max(r, key=r.get) for r in sol}
        q = f"{join(n)} ran a race with no ties. Exactly one of the following statements is false:\n" + "\n".join(f"{i}. {s}" for i, (s, _) in enumerate(S, 1)) + "\n"
        if len(w) == 1:
            return R("one_false", "name", q + "Who won the race?", w.pop(), 3)
        if len(l) == 1:
            return R("one_false", "name", q + "Who finished last?", l.pop(), 3)
    return None


def truth_eval():
    v = {c: pick([True, False]) for c in "PQRS"[:rint(3, 4)]}
    def e(d):
        if d == 0 or random.random() < .15:
            c = pick(list(v))
            return c, v[c]
        o = pick(["and", "or", "not", "imp", "xor"])
        a, x = e(d - 1)
        if o == "not":
            return f"not {a}" if len(a) == 1 else f"not ({a})", not x
        b, y = e(d - 1)
        w = lambda s: s if len(s) == 1 else f"({s})"
        return {"and": (f"{w(a)} and {w(b)}", x and y), "or": (f"{w(a)} or {w(b)}", x or y), "imp": (f"if {w(a)} then {w(b)}", (not x) or y), "xor": (f"exactly one of {w(a)} and {w(b)}", x != y)}[o]
    s, x = e(3)
    if len(s) < 14 or len(s) > 130:
        return None
    return R("truth_eval", "word", "Suppose " + join(f"{c} is {'true' if t else 'false'}" for c, t in v.items()) + f". An 'or' statement is true if at least one side is true, and an 'if A then B' statement is false only when A is true and B is false. Is the following statement true or false?\n{s}\n", x, 3, "Answer with just one word: true or false.")


def logic_gates():
    I = {c: rint(0, 1) for c in "ABC"}
    f = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b, "NAND": lambda a, b: 1 - (a & b), "NOR": lambda a, b: 1 - (a | b)}
    v, T, av = dict(I), [], list(I)
    for i in range(rint(3, 5)):
        g = pick(list(f))
        a, b = random.sample(av[-4:], 2)
        z = f"G{i + 1}"
        v[z] = f[g](v[a], v[b])
        T.append(f"{z} = {a} {g} {b}")
        av.append(z)
    return R("logic_gates", "integer", "A circuit has inputs " + join(f"{c} = {x}" for c, x in I.items()) + ". Its gates are: " + "; ".join(T) + f". What is the output of {av[-1]}?", v[av[-1]], 2, "Answer with just 0 or 1.")


def exactly_k():
    a = names(3)
    th = random.sample("chess tennis hockey cricket music painting".split(), 3)
    best = None
    for _ in range(40):
        T = {p: h for p, h in zip(a, random.sample(th, 3))}
        S = [(p, h, pick([True, False])) for p in a for h in th]
        random.shuffle(S)
        S = S[:3]
        t = sum((T[p] == h) == s for p, h, s in S)
        sol = [dict(zip(a, z)) for z in itertools.permutations(th) if sum((dict(zip(a, z))[p] == h) == s for p, h, s in S) == t]
        if len(sol) == 1 and len(S) == 3 and t < 3:
            best = (T, S, t)
            break
    if not best:
        return None
    T, S, t = best
    q = f"{join(a)} each have a different hobby: {join(sorted(th))}. " + " ".join(f"({i}) {p}'s hobby is {'' if s else 'not '}{h}." for i, (p, h, s) in enumerate(S, 1)) + f" {['None', 'Exactly one', 'Exactly two'][t]} of these three statements {'is' if t < 2 else 'are'} true. "
    p = pick(a)
    return R("exactly_k", "word", q + f"What is {p}'s hobby?", T[p], 3)


def suff():
    """Data sufficiency with exact checks over a small universe."""
    lo, hi = 10, 60
    U = range(lo, hi)
    x = rint(lo, hi - 1)
    F = [("is even" if x % 2 == 0 else "is odd", lambda n: n % 2 == x % 2), (f"is a multiple of {pick([3, 5, 7])}", None), (f"leaves remainder {x % 4} when divided by 4", lambda n: n % 4 == x % 4),
         (f"is greater than {x - rint(1, 12)}", None), (f"has digits that add up to {sum(map(int, str(x)))}", lambda n: sum(map(int, str(n))) == sum(map(int, str(x)))), (f"has {x % 10} as its last digit", lambda n: n % 10 == x % 10), (f"has {x // 10} as its first digit", lambda n: n // 10 == x // 10),
         ("is a perfect square", lambda n: math.isqrt(n) ** 2 == n), ("is a prime number", lambda n: all(n % d for d in range(2, n)))]
    G = []
    for s, f in F:
        if f is None:
            k = int(s.split()[-1])
            f = (lambda k: lambda n: n % k == 0)(k) if "multiple" in s else (lambda k: lambda n: n > k)(k)
        if f(x):
            G.append((s, f))
    if len(G) < 2:
        return None
    (a, f), (b, g) = random.sample(G, 2)
    A, B, C = [n for n in U if f(n)], [n for n in U if g(n)], [n for n in U if f(n) and g(n)]
    r = "D" if len(A) == 1 and len(B) == 1 else "A" if len(A) == 1 else "B" if len(B) == 1 else "C" if len(C) == 1 else "E"
    if r == "E" and random.random() < .6:
        return None
    return R("data_sufficiency", "word", f"N is a whole number from {lo} to {hi - 1}. What is N?\nStatement 1: N {a}.\nStatement 2: N {b}.\nChoose A if statement 1 alone is enough but statement 2 alone is not; B if statement 2 alone is enough but statement 1 alone is not; C if both together are enough but neither alone is; D if each statement alone is enough; "
             "E if even both together are not enough.", r, 3, "Answer with just the letter.")


def letter_analogy():
    k = pick(["shift", "rev", "opp"])
    n = rint(3, 4)
    w = lambda: "".join(random.sample(ALPHA[:20], n))
    a, c = w(), w()
    if k == "shift":
        d = [rint(1, 5)] * n if pick([0, 1]) else list(range(1, n + 1))
        f = lambda s: "".join(ALPHA[(ALPHA.index(x) + y) % 26] for x, y in zip(s, d))
    elif k == "rev":
        f = lambda s: s[::-1]
    else:
        f = lambda s: "".join(ALPHA[25 - ALPHA.index(x)] for x in s)
    return R("letter_analogy", "sequence", f"{a} is to {f(a)} as {c} is to which group of letters? The same rule is used both times.", f(c), 2, "Answer with just the letters, no spaces.")


# ---------------------------------------------------------------- numbers and aptitude
def digits_pages():
    if pick([0, 1]):
        p = rint(15, 420)
        return R("page_digits", "integer", f"The pages of a book are numbered 1 to {p}. How many digits are printed in total to number all the pages?", sum(len(str(i)) for i in range(1, p + 1)), 2)
    a, d = rint(40, 200), rint(1, 9)
    return R("page_digits", "integer", f"All whole numbers from 1 to {a} are written down. How many times is the digit {d} written?", sum(str(i).count(str(d)) for i in range(1, a + 1)), 3)


def matchsticks():
    c = {0: 6, 1: 2, 2: 5, 3: 5, 4: 4, 5: 5, 6: 6, 7: 3, 8: 7, 9: 6}
    n = rint(100, 99999)
    if pick([0, 1]):
        return R("matchsticks", "integer", "Digits are made of matchsticks as on a digital clock: " + ", ".join(f"{d} uses {k}" for d, k in c.items()) + f". How many matchsticks are needed to write the number {n}?", sum(c[int(d)] for d in str(n)), 1)
    m = rint(4, 13)
    best = max(int("".join(map(str, p))) for L in range(1, m // 2 + 1) for p in ([[7] + [1] * ((m - 3) // 2)] if m % 2 and L == 1 else [[1] * (m // 2)] if m % 2 == 0 and L == 1 else []))
    return R("matchsticks", "integer", "Digits are made of matchsticks as on a digital clock: " + ", ".join(f"{d} uses {k}" for d, k in c.items()) + f". What is the largest whole number that can be made with exactly {m} matchsticks?", best, 3)


def mixture():
    k = pick(["avg", "add", "ratio"])
    if k == "avg":
        a, b, p, q = rint(2, 20), rint(2, 20), 5 * rint(2, 18), 5 * rint(2, 18)
        return R("mixture", "decimal", f"{a} litres of a {p}% salt solution are mixed with {b} litres of a {q}% salt solution. What is the percentage of salt in the mixture?", num(Fr(a * p + b * q, a + b)), 2)
    if k == "add":
        v, p = 10 * rint(2, 12), 5 * rint(4, 12)
        q = p - 5 * rint(1, p // 5 - 1)
        x = Fr(v * p, q) - v
        if x.denominator != 1:
            return None
        return R("mixture", "integer", f"A {v} litre solution contains {p}% acid. How many litres of water must be added to reduce the acid to {q}%?", x, 3)
    a, b, t = rint(2, 7), rint(1, 6), rint(3, 12)
    w = rint(1, 12)
    r = Fr(a * t, b * t + w)
    return R("mixture", "decimal", f"A can holds {(a + b) * t} litres of milk and water in the ratio {a}:{b}. {w} litre{'s' if w > 1 else ''} of water {'are' if w > 1 else 'is'} added. How many litres of milk are there now for each litre of water?", num(r), 2)


def percent_chain():
    p = rint(2, 40) * 50
    T, v = [], Fr(p)
    for _ in range(rint(2, 3)):
        c = 5 * rint(1, 8)
        s = pick([1, -1])
        v = v * (100 + s * c) / 100
        T.append(f"{'increased' if s > 0 else 'reduced'} by {c}%")
    if pick([0, 1]):
        return R("percent_chain", "decimal", f"The price of a coat is ₹{p}. The price is {', then '.join(T)}. What is the final price in rupees?", num(v), 2)
    ch = (v / p - 1) * 100
    if ch == 0:
        return None
    return R("percent_chain", "decimal", f"The price of a coat is {', then '.join(T)}. By what percentage has the price {'risen' if ch > 0 else 'fallen'} overall?", num(abs(ch)), 3)


def profit():
    c, m, d = 20 * rint(5, 80), 5 * rint(2, 16), 5 * rint(1, 8)
    s = Fr(c) * (100 + m) / 100 * (100 - d) / 100
    if s == c:
        return None
    k = pick(["sp", "pct", "cost"])
    if k == "sp":
        return R("profit_loss", "decimal", f"A trader buys a chair for ₹{c}, marks it up by {m}% and then gives a {d}% discount on the marked price. At what price, in rupees, is it sold?", num(s), 2)
    if k == "pct":
        return R("profit_loss", "decimal", f"A trader marks goods {m}% above cost and gives a {d}% discount on the marked price. What is the {'profit' if s > c else 'loss'} percentage?", num(abs(s / c - 1) * 100), 3)
    p = 5 * rint(1, 10)
    sp = Fr(c) * (100 + p) / 100
    if sp.denominator != 1:
        return None
    return R("profit_loss", "integer", f"By selling a chair for ₹{sp}, a trader makes a profit of {p}%. What did the chair cost the trader, in rupees?", c, 2)


def avg_speed():
    k = pick(["same", "diff", "meet", "late"])
    a, b = random.sample([20, 24, 30, 36, 40, 45, 48, 50, 60, 72, 75, 80, 90], 2)
    if k == "same":
        return R("speed", "decimal", f"A car drives from P to Q at {a} km/h and returns along the same road at {b} km/h. What is its average speed for the whole trip, in km/h?", num(Fr(2 * a * b, a + b)), 2)
    if k == "diff":
        t, u = rint(1, 5), rint(1, 5)
        return R("speed", "decimal", f"A car travels for {t} hour{'s' if t > 1 else ''} at {a} km/h and then for {u} hour{'s' if u > 1 else ''} at {b} km/h. What is its average speed in km/h?", num(Fr(a * t + b * u, t + u)), 1)
    if k == "meet":
        t = Fr(rint(2, 12), 2)
        n = names(2)
        return R("speed", "decimal", f"{n[0]} and {n[1]} start at the same time from two towns {num((a + b) * t)} km apart and drive towards each other at {a} km/h and {b} km/h. After how many hours do they meet?", num(t), 2)
    a, b = sorted((a, b))
    D = a * b * rint(1, 4) // math.gcd(a, b)
    m = Fr(D, a) - Fr(D, b)
    m1 = rint(5, 20)
    tot = m * 60
    if tot.denominator != 1 or not m1 < tot <= 240:
        return None
    return R("speed", "integer", f"If a bus drives at {a} km/h, it arrives {tot - m1} minutes late. If it drives at {b} km/h, it arrives {m1} minutes early. How far is the journey, in km?", D, 3)


def interest():
    p, r, t = 500 * rint(1, 20), rint(2, 12), rint(2, 3)
    if pick([0, 1]):
        t = rint(2, 8)
        return R("interest", "decimal", f"₹{p} is invested at {r}% simple interest per year. How much interest, in rupees, is earned in {t} years?", num(Fr(p * r * t, 100)), 1)
    return R("interest", "decimal", f"₹{p} is invested at {r}% interest per year, compounded yearly. What is the total amount, in rupees, after {t} years?", num(p * Fr(100 + r, 100) ** t), 2)


def exam_marks():
    n, a, b = rint(4, 20) * 5, rint(2, 5), rint(1, 2)
    c = rint(n // 3, n - 2)
    if pick([0, 1]):
        return R("exam_marks", "integer", f"A test has {n} questions. Each correct answer earns {a} marks and each wrong answer loses {b} mark{'s' if b > 1 else ''}. A student answers every question and scores {c * a - (n - c) * b} marks. How many answers are correct?", c, 2)
    u = rint(1, n - c)
    return R("exam_marks", "integer", f"A test has {n} questions. Each correct answer earns {a} marks, each wrong answer loses {b} mark{'s' if b > 1 else ''} and a blank earns nothing. A student leaves {u} question{'s' if u > 1 else ''} blank and gets {c} right. What is the score?", c * a - (n - c - u) * b, 1)


def think_number():
    x = rint(2, 40)
    v, T = Fr(x), []
    for _ in range(rint(3, 5)):
        o = pick(["+", "-", "*", "/", "sq"])
        k = rint(2, 12)
        if o == "+":
            v += k; T.append(f"add {k}")
        elif o == "-" and v > k:
            v -= k; T.append(f"subtract {k}")
        elif o == "*" and v * k < 2000:
            k = rint(2, 6); v *= k; T.append({2: "double the result", 3: "triple the result"}.get(k, f"multiply by {k}"))
        elif o == "/":
            ds = [d for d in range(2, 10) if v % d == 0]
            if ds:
                k = pick(ds); v /= k; T.append(f"divide by {k}")
    if len(T) < 3:
        return None
    return R("think_number", "integer", f"I think of a number. Then I {', then '.join(T).replace('double the result', 'double the result')}. I get {num(v)}. What number did I think of?", x, 2)


def tariff():
    s = sorted(random.sample([20, 30, 50, 60, 80, 100, 120, 150], 2))
    r = sorted(random.sample(range(2, 13), 3), reverse=pick([True, False]))
    u, f = rint(10, 260), pick([0, 25, 40, 50])
    c = min(u, s[0]) * r[0] + max(0, min(u, s[1]) - s[0]) * r[1] + max(0, u - s[1]) * r[2]
    q = f"Electricity costs ₹{r[0]} per unit for the first {s[0]} units, ₹{r[1]} per unit for the next {s[1] - s[0]} units and ₹{r[2]} per unit after that" + (f", plus a fixed charge of ₹{f}. " if f else ". ")
    if pick([0, 1, 1]):
        return R("tariff", "integer", q + f"What is the bill, in rupees, for {u} units?", c + f, 2)
    return R("tariff", "integer", q + f"A bill comes to ₹{c + f}. How many units were used?", u, 3)


def work_together():
    a, b = random.sample([4, 5, 6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 36], 2)
    n = names(3)
    k = pick(["two", "left", "alt", "eff"])
    if k == "two":
        return R("work", "decimal", f"{n[0]} can finish a job alone in {a} days and {n[1]} in {b} days. How many days do they need working together?", num(1 / (Fr(1, a) + Fr(1, b))), 1)
    if k == "left":
        d = rint(1, 4)
        r = 1 - d * (Fr(1, a) + Fr(1, b))
        if r <= 0:
            return None
        return R("work", "decimal", f"{n[0]} can finish a job alone in {a} days and {n[1]} in {b} days. They work together for {d} day{'s' if d > 1 else ''}, then {n[0]} leaves. How many more days does {n[1]} need to finish the job?", num(r * b), 3)
    if k == "alt":
        w, d = Fr(0), 0
        while w < 1:
            s = Fr(1, a if d % 2 == 0 else b)
            if w + s > 1:
                d += (1 - w) / s
                break
            w, d = w + s, d + 1
        return R("work", "decimal", f"{n[0]} can finish a job alone in {a} days and {n[1]} in {b} days. They work on alternate days, one at a time, and {n[0]} starts. After how many days is the job finished?", num(d), 3)
    m, d, h = rint(4, 20), rint(3, 15), rint(4, 10)
    m2, h2 = rint(4, 20), rint(4, 10)
    return R("work", "decimal", f"{m} workers finish a job in {d} days working {h} hours a day. How many days would {m2} workers need for the same job, working {h2} hours a day at the same rate?", num(Fr(m * d * h, m2 * h2)), 2)


def average_change():
    n, a = rint(4, 30), rint(10, 60)
    k = pick(["join", "leave", "swap"])
    if k == "join":
        x = pick([-3, -2, -1, 1, 2, 3])
        v = (a + x) * (n + 1) - a * n
        return None if v <= 0 else R("average_change", "integer", f"The average age of {n} people is {a} years. When one more person joins, the average becomes {a + x} years. How old is the new person?", v, 2)
    if k == "leave":
        x = pick([-2, -1, 1, 2])
        v = a * n - (a + x) * (n - 1)
        return None if v <= 0 else R("average_change", "integer", f"The average weight of {n} people is {a} kg. When one person leaves, the average becomes {a + x} kg. What was that person's weight in kg?", v, 2)
    w, d = rint(30, 70), rint(1, 3)
    return R("average_change", "integer", f"In a team of {n}, a player weighing {w} kg is replaced by a new player, and the average weight rises by {d} kg. What is the new player's weight in kg?", w + n * d, 2)


def ratio_split():
    r = [rint(1, 9) for _ in range(3)]
    g = math.gcd(*r)
    r = [x // g for x in r]
    u = 10 * rint(2, 40)
    n = names(3)
    k = pick(["share", "diff", "total"])
    if k == "share":
        i = rint(0, 2)
        return R("ratio", "integer", f"₹{sum(r) * u} is divided among {join(n)} in the ratio {r[0]}:{r[1]}:{r[2]}. How many rupees does {n[i]} get?", r[i] * u, 1)
    i, j = random.sample(range(3), 2)
    if r[i] <= r[j]:
        return None
    if k == "diff":
        l = ({0, 1, 2} - {i, j}).pop()
        return R("ratio", "integer", f"Some money is divided among {join(n)} in the ratio {r[0]}:{r[1]}:{r[2]}. {n[i]} gets ₹{(r[i] - r[j]) * u} more than {n[j]}. How many rupees does {n[l]} get?", r[l] * u, 2)
    return R("ratio", "integer", f"Some money is divided among {join(n)} in the ratio {r[0]}:{r[1]}:{r[2]}. {n[i]} gets ₹{(r[i] - r[j]) * u} more than {n[j]}. What is the total amount in rupees?", sum(r) * u, 2)


def handshakes():
    n = rint(4, 25)
    k = pick(["f", "b", "teams", "couples", "matches"])
    if k == "f":
        return R("handshakes", "integer", f"At a party, each of the {n} guests shakes hands exactly once with every other guest. How many handshakes are there?", n * (n - 1) // 2, 1)
    if k == "b":
        return R("handshakes", "integer", f"At a party, every guest shakes hands exactly once with every other guest. There are {n * (n - 1) // 2} handshakes in total. How many guests are there?", n, 2)
    if k == "teams":
        a, b = rint(3, 12), rint(3, 12)
        return R("handshakes", "integer", f"Two teams with {a} and {b} players meet. Every player shakes hands once with every player of the other team, but not with teammates. How many handshakes are there?", a * b, 1)
    if k == "couples":
        c = rint(3, 10)
        return R("handshakes", "integer", f"{NUM.get(c, c).capitalize()} couples attend a dinner. Everyone shakes hands once with every other person except their own partner. How many handshakes are there?", 2 * c * (2 * c - 2) // 2, 2)
    m = rint(5, 200)
    return R("handshakes", "integer", f"{m} players enter a knock-out tournament in which the loser of each match is out and there are no draws. How many matches are played to find the winner?", m - 1, 2)


def squares_grid():
    n, m = rint(2, 8), rint(2, 8)
    k = pick(["sq", "rect", "rect", "tri"])
    if k == "sq":
        return R("grid_shapes", "integer", f"A rectangular board is divided into {n} rows and {m} columns of equal small squares. How many squares of all sizes can be found on the board?", sum((n - i) * (m - i) for i in range(min(n, m))), 2)
    if k == "rect":
        return R("grid_shapes", "integer", f"A rectangular board is divided into {n} rows and {m} columns of equal small squares. How many rectangles of all sizes, squares included, can be found on the board?", n * (n + 1) * m * (m + 1) // 4, 3)
    p = rint(4, 12)
    return R("grid_shapes", "integer", f"{NUM.get(p, p)} points lie on a circle. How many different triangles can be drawn with corners at these points?".capitalize(), math.comb(p, 3), 2)


def roman():
    V = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    def r(n):
        s = ""
        for v, c in V:
            while n >= v:
                s, n = s + c, n - v
        return s
    a, b = rint(20, 900), rint(5, 400)
    k = pick(["add", "sub", "to", "from"])
    if k == "add":
        return R("roman", "integer", f"What is {r(a)} + {r(b)} as an ordinary number?", a + b, 2)
    if k == "sub" and a > b:
        return R("roman", "word", f"What is {r(a)} - {r(b)} in Roman numerals?", r(a - b), 3, "Answer with just the Roman numeral.")
    if k == "to":
        return R("roman", "word", f"Write {a + b} in Roman numerals.", r(a + b), 1, "Answer with just the Roman numeral.")
    return R("roman", "integer", f"Which number is written as {r(a)} in Roman numerals?", a, 1)


def base_conv():
    n, b = rint(10, 300), pick([2, 3, 4, 5, 6, 7, 8])
    def c(n, b):
        s = ""
        while n:
            s, n = str(n % b) + s, n // b
        return s
    k = pick(["to", "from", "add"])
    if k == "to":
        return R("number_base", "integer", f"Write the decimal number {n} in base {b}.", c(n, b), 2)
    if k == "from":
        return R("number_base", "integer", f"The number {c(n, b)} is written in base {b}. What is it in decimal?", n, 2)
    m = rint(3, 60)
    return R("number_base", "integer", f"Add the base-{b} numbers {c(n, b)} and {c(m, b)}. Give the result in base {b}.", c(n + m, b), 3)


def cipher_rule():
    w = pick(WORDS)
    k = pick(["caesar", "atbash", "rail", "swap", "vowel", "dec"])
    if k in ("caesar", "dec"):
        d = rint(1, 9)
        e = "".join(ALPHA[(ALPHA.index(c) + d) % 26] for c in w)
        if k == "caesar":
            return R("cipher", "word", f"To encode a word, replace every letter by the letter {d} place{'s' if d > 1 else ''} later in the alphabet, continuing from A after Z. How is {w} encoded?", e, 2)
        return R("cipher", "word", f"A word was encoded by replacing every letter by the letter {d} place{'s' if d > 1 else ''} later in the alphabet, continuing from A after Z. The result is {e}. What was the word?", w, 2)
    if k == "atbash":
        return R("cipher", "word", f"To encode a word, replace A by Z, B by Y, C by X and so on. How is {w} encoded?", "".join(ALPHA[25 - ALPHA.index(c)] for c in w), 2)
    if k == "rail":
        return R("cipher", "word", f"To encode a word, write first the letters in odd positions (1st, 3rd, 5th, ...) and then the letters in even positions. How is {w} encoded?", w[::2] + w[1::2], 2)
    if k == "swap":
        x = list(w)
        for i in range(0, len(x) - 1, 2):
            x[i], x[i + 1] = x[i + 1], x[i]
        return R("cipher", "word", f"To encode a word, swap the 1st and 2nd letters, then the 3rd and 4th, and so on. A letter left over at the end stays where it is. How is {w} encoded?", "".join(x), 2)
    v = "AEIOU"
    return R("cipher", "word", f"To encode a word, replace each vowel by the next vowel (A by E, E by I, I by O, O by U, U by A) and each other letter by the next letter of the alphabet (B by C, and so on, with Z by A). How is {w} encoded?", "".join(v[(v.index(c) + 1) % 5] if c in v else ALPHA[(ALPHA.index(c) + 1) % 26] for c in w), 3)


def word_count():
    w = random.sample(WORDS, rint(4, 7))
    k = pick(["vowel", "len", "common", "double"])
    if k == "vowel":
        t = rint(2, 3)
        return R("word_filter", "integer", f"Here is a list of words: {', '.join(w)}. How many of them contain exactly {t} vowels? The vowels are A, E, I, O and U, and repeated vowels are counted each time.", sum(sum(c in "AEIOU" for c in x) == t for x in w), 2)
    if k == "len":
        c = pick("AEIORNTL")
        return R("word_filter", "integer", f"Here is a list of words: {', '.join(w)}. How many of them contain the letter {c}?", sum(c in x for x in w), 1)
    if k == "common":
        a, b = w[:2]
        return R("word_filter", "integer", f"How many different letters appear in both {a} and {b}?", len(set(a) & set(b)), 2)
    x = pick(w)
    s = sum(ALPHA.index(c) + 1 for c in x)
    return R("word_filter", "integer", f"Give each letter its position in the alphabet as a value (A = 1, B = 2, ..., Z = 26). What is the sum of the values of the letters of {x}?", s, 2)


def barter():
    n = random.sample("apple banana cherry mango lemon melon peach plum".split(), 3)
    a, b, c, d = rint(2, 7), rint(2, 9), rint(2, 7), rint(2, 9)
    q = rint(1, 6) * a * c // math.gcd(a, c)
    r = Fr(q * b * d, a * c)
    if r.denominator != 1:
        return None
    s = lambda k, w: f"{k} {w if k == 1 else w[:-1] + 'ies' if w.endswith('y') else w + ('es' if w[-1] in 'oh' else 's')}"
    return R("barter", "integer", f"At a market, {s(a, n[0])} can be exchanged for {s(b, n[1])}, and {s(c, n[1])} for {s(d, n[2])}. How many {s(2, n[2])[2:]} can you get for {s(q, n[0])}?", r, 2)


def snail_like_tank():
    c, a, b = rint(5, 40) * 10, rint(3, 15), rint(1, 9)
    if a <= b:
        return None
    k = pick(["both", "seq"])
    t = Fr(c, a - b)
    if k == "both":
        return R("tank", "decimal", f"A tank holds {c} litres and is empty. A tap fills it at {a} litres per minute while a leak drains {b} litre{'s' if b > 1 else ''} per minute. How many minutes does it take to fill the tank?", num(t), 2)
    m = rint(2, 9)
    if a * m >= c:
        return None
    return R("tank", "decimal", f"A tank holds {c} litres and is empty. A tap fills it at {a} litres per minute. After {m} minutes a second tap that gives {b} litre{'s' if b > 1 else ''} per minute is opened as well. How many minutes after the start is the tank full?", num(m + Fr(c - a * m, a + b)), 3)


def coins_total():
    a, b = random.sample([1, 2, 5, 10, 20], 2)
    x, y = rint(2, 25), rint(2, 25)
    th = pick(["coins", "notes"])
    p = names(1)[0]
    return R("coins_total", "integer", f"{p} has {x + y} {th}, all of them ₹{a} or ₹{b} {th}, worth ₹{a * x + b * y} in total. How many ₹{a} {th} does {p} have?", x, 2)


def chinese_rem():
    m = random.sample([2, 3, 4, 5, 6, 7, 8, 9, 11], rint(2, 3))
    n = rint(10, 200)
    r = [n % k for k in m]
    lo = 1
    s = next(i for i in range(lo, 10 ** 5) if all(i % k == x for k, x in zip(m, r)))
    if s < 5:
        return None
    th = pick(THINGS)
    return R("remainder_puzzle", "integer", f"When some {th} are put into groups of {m[0]}, {r[0]} {'is' if r[0] == 1 else 'are'} left over. " + " ".join(f"In groups of {k}, {x} {'is' if x == 1 else 'are'} left over." for k, x in zip(m[1:], r[1:])) + f" What is the smallest possible number of {th}?", s, 3)


def number_facts():
    a, b = rint(12, 180), rint(12, 180)
    k = pick(["hcf", "lcm", "div", "prime", "cut", "last"])
    if k == "hcf":
        return R("number_facts", "integer", f"What is the largest number that divides both {a} and {b} exactly?", math.gcd(a, b), 1)
    if k == "lcm":
        a, b = rint(4, 40), rint(4, 40)
        return R("number_facts", "integer", f"What is the smallest number that is divisible by both {a} and {b}?", a * b // math.gcd(a, b), 1)
    if k == "div":
        return R("number_facts", "integer", f"How many positive whole numbers divide {a} exactly, including 1 and {a}?", sum(a % i == 0 for i in range(1, a + 1)), 2)
    if k == "prime":
        a = rint(10, 80)
        b = a + rint(10, 40)
        return R("number_facts", "integer", f"How many prime numbers are there between {a} and {b}, both included?", sum(all(i % d for d in range(2, math.isqrt(i) + 1)) for i in range(a, b + 1)), 2)
    if k == "cut":
        g = rint(3, 30)
        x, y, z = [g * v for v in random.sample(range(2, 13), 3)]
        g = math.gcd(x, y, z)
        return R("number_facts", "integer", f"Three ropes are {x} cm, {y} cm and {z} cm long. They are cut into equal pieces that are as long as possible, with nothing left over. How many pieces are there in total?", (x + y + z) // g, 3)
    n, e = rint(2, 9), rint(5, 60)
    return R("number_facts", "integer", f"What is the last digit of {n} multiplied by itself so that {n} appears {e} times as a factor (that is, {n} to the power {e})?", pow(n, e, 10), 3)


def date_calc():
    d = datetime.date(rint(2015, 2032), rint(1, 12), rint(1, 28))
    n = rint(15, 220)
    e = d + datetime.timedelta(n)
    f = lambda x: f"{x.day} {x.strftime('%B')} {x.year}"
    k = pick(["days", "wd", "wd2"])
    if k == "days":
        return R("date_calc", "integer", f"How many days are there from {f(d)} to {f(e)}, not counting the first day but counting the last?", n, 2)
    if k == "wd":
        return R("date_calc", "day", f"{f(d)} is a {DAYS[d.weekday()]}. What day of the week is {f(e)}?", DAYS[e.weekday()], 3)
    w = rint(0, 6)
    c = sum((d.replace(day=1) + datetime.timedelta(i)).weekday() == w for i in range(31) if (d.replace(day=1) + datetime.timedelta(i)).month == d.month)
    return R("date_calc", "integer", f"The first day of a month with {[31, 29 if d.year % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][d.month - 1]} days is a {DAYS[d.replace(day=1).weekday()]}. How many {DAYS[w]}s are there in that month?", c, 2)


def shadows():
    a, b, k = rint(2, 9), rint(2, 12), rint(2, 12)
    return R("proportion", "decimal", pick([f"A {a} m pole casts a shadow of {b} m. At the same time, a tower casts a shadow of {b * k} m. How tall is the tower, in metres?", f"A machine makes {a * 10} parts in {b} minutes. At the same rate, how many parts does it make in {b * k} minutes?".replace(f"{a * 10} parts", f"{a} parts")]), num(Fr(a * k)), 1) if pick([0, 1]) else \
        R("proportion", "decimal", f"{a} machines make {b * a} parts in {k} hours. How many hours do {a + 2} machines need to make {(b + 1) * a} parts at the same rate?", num(Fr((b + 1) * a * k, b * (a + 2)) if b else 0), 3)


def votes():
    p, i = 5 * rint(11, 16), 5 * rint(1, 3)
    t = 200 * rint(5, 60)
    v = Fr(t * (100 - i), 100)
    m = v * (2 * p - 100) / 100
    if m.denominator != 1:
        return None
    if pick([0, 1]):
        return R("election", "integer", f"In an election with two candidates, {t} votes were cast and {i}% of them were invalid. The winner got {p}% of the valid votes. By how many votes did the winner win?", m, 2)
    return R("election", "integer", f"In an election with two candidates, all votes were valid. The winner got {p}% of the votes and won by {t * (2 * p - 100) // 100} votes. How many votes were cast?", t, 2)


def cut_pieces():
    k = pick(["cut", "stairs", "trees", "fold"])
    if k == "cut":
        n, m = rint(3, 9), rint(2, 12)
        n2 = rint(3, 12)
        return R("cutting", "decimal", f"It takes {(n - 1) * m} minutes to saw a log into {n} pieces. Each cut takes the same time. How many minutes does it take to saw a similar log into {n2} pieces?", (n2 - 1) * m, 2)
    if k == "stairs":
        a, b, t = rint(3, 8), rint(9, 20), rint(2, 12)
        return R("cutting", "integer", f"{names(1)[0]} takes {(a - 1) * t} seconds to climb from floor 1 to floor {a}. At the same speed, how many seconds does it take to climb from floor 1 to floor {b}?", (b - 1) * t, 2)
    if k == "trees":
        n, d = rint(6, 40), rint(2, 12)
        if pick([0, 1]):
            return R("cutting", "integer", f"{n} trees stand around a circular pond, {d} m apart along the edge. How long is the edge of the pond in metres?", n * d, 2)
        return R("cutting", "integer", f"{n} trees stand in a straight line, {d} m apart. How far is it from the first tree to the last, in metres?", (n - 1) * d, 1)
    f = rint(2, 6)
    return R("cutting", "integer", f"A long strip of paper is folded in half {NUM[f]} times, always in the same direction, and then unfolded. How many creases are there?", 2 ** f - 1, 2)


def seating_count():
    n = rint(3, 7)
    a = names(n)
    k = pick(["adj", "nadj", "end", "circ"])
    p = list(itertools.permutations(range(n))) if n < 8 else []
    x, y = a[0], a[1]
    if k == "adj":
        return R("seating_count", "integer", f"In how many different orders can {join(a)} stand in a row if {x} and {y} must be next to each other?", 2 * math.factorial(n - 1), 2)
    if k == "nadj":
        return R("seating_count", "integer", f"In how many different orders can {join(a)} stand in a row if {x} and {y} must not be next to each other?", math.factorial(n) - 2 * math.factorial(n - 1), 3)
    if k == "end":
        return R("seating_count", "integer", f"In how many different orders can {join(a)} stand in a row if {x} must be at one of the two ends?", 2 * math.factorial(n - 1), 2)
    return R("seating_count", "integer", f"In how many different ways can {join(a)} sit around a round table? Two arrangements are the same if everyone has the same neighbour on the left and on the right.", math.factorial(n - 1), 2)


def min_moves_sort():
    n = rint(4, 6)
    p = random.sample(range(1, n + 1), n)
    s, c = list(p), 0
    for i in range(n):
        while s[i] != i + 1:
            j = s[i] - 1
            s[i], s[j] = s[j], s[i]
            c += 1
    if c == 0:
        return None
    if pick([0, 1]):
        return R("min_swaps", "integer", f"The cards {', '.join(map(str, p))} lie in a row. In one move you may swap any two cards. What is the minimum number of moves needed to put them in increasing order?", c, 3)
    inv = sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
    return R("min_swaps", "integer", f"The cards {', '.join(map(str, p))} lie in a row. In one move you may swap two neighbouring cards. What is the minimum number of moves needed to put them in increasing order?", inv, 3)


def weigh():
    n = pick([rint(2, 9), rint(10, 27), rint(28, 81)])
    w = 0
    while 3 ** w < n:
        w += 1
    return R("coin_weighing", "integer", f"One of {n} coins that look the same is heavier than the others. Using a balance scale without weights, what is the smallest number of weighings that is always enough to find it?", w, 2)


def tower_view():
    n = rint(5, 8)
    h = random.sample(range(1, 30), n)
    c = lambda x: sum(v > max(x[:i], default=0) for i, v in enumerate(x))
    s = pick(["left", "right"])
    return R("skyline", "integer", f"Buildings in a row have these heights from left to right: {', '.join(map(str, h))}. A building can be seen from one side if no building in front of it is as tall or taller. How many buildings can be seen from the {s} end?", c(h if s == "left" else h[::-1]), 2)


def magic_ops():
    a, b, c = rint(2, 9), rint(2, 9), rint(1, 9)
    F = [(f"{'{x}'} # {'{y}'} means {a} times {'{x}'} plus {b} times {'{y}'}", lambda x, y: a * x + b * y), (f"{'{x}'} # {'{y}'} means the product of {'{x}'} and {'{y}'}, minus {c}", lambda x, y: x * y - c), ("{x} # {y} means the square of {x} minus {y}", lambda x, y: x * x - y),
         ("{x} # {y} means the sum of {x} and {y} multiplied by their difference {x} - {y}", lambda x, y: (x + y) * (x - y))]
    s, f = pick(F)
    p, q, r = rint(2, 9), rint(2, 9), rint(2, 6)
    s = "For any numbers x and y, " + s.replace("{x}", "x").replace("{y}", "y") + ". "
    if pick([0, 1]):
        return R("new_operator", "integer", s + f"What is ({p} # {q}) # {r}?", f(f(p, q), r), 3)
    return R("new_operator", "integer", s + f"What is {p} # ({q} # {r})?", f(p, f(q, r)), 3)


def grid_sums():
    g = [[rint(1, 12) for _ in range(3)] for _ in range(3)]
    hide = random.sample([(i, j) for i in range(3) for j in range(3)], rint(3, 4))
    # solvable by repeated elimination of single unknowns
    left = set(hide)
    ch = True
    while ch and left:
        ch = False
        for ln in [[(i, j) for j in range(3)] for i in range(3)] + [[(i, j) for i in range(3)] for j in range(3)]:
            u = [c for c in ln if c in left]
            if len(u) == 1:
                left.discard(u[0])
                ch = True
    if left:
        return None
    a = hide[0]
    t = "\n".join(" ".join("?" if (i, j) in hide else str(g[i][j]) for j in range(3)) + f" | {sum(g[i])}" for i in range(3))
    return R("grid_sums", "integer", f"In this 3 x 3 grid of whole numbers, the number after each bar is the sum of that row, and the last line gives the sums of the three columns.\n{t}\n{' '.join(str(sum(g[i][j] for i in range(3))) for j in range(3))}\nWhich number is in row {a[0] + 1}, column {a[1] + 1}?", g[a[0]][a[1]], 3)


def who_is_where():
    k = 3
    n, c, j = names(3), random.sample("Delhi Mumbai Chennai Kolkata Pune Jaipur".split(), 3), random.sample("doctor teacher engineer lawyer pilot chef".split(), 3)
    P = [(n[i], c[i], j[i]) for i in range(3)]
    pc, pj = {a: b for a, b, _ in P}, {a: z for a, _, z in P}
    cl = []
    for a, b, z in P:
        cl += [(f"{a} lives in {b}.", lambda C, J, a=a, b=b: C[a] == b), (f"{a} is the {z}.", lambda C, J, a=a, z=z: J[a] == z), (f"The {z} lives in {b}.", lambda C, J, b=b, z=z: any(C[p] == b and J[p] == z for p in C))]
        for b2 in c:
            if b2 != b:
                cl.append((f"{a} does not live in {b2}.", lambda C, J, a=a, b2=b2: C[a] != b2))
        for z2 in j:
            if z2 != z:
                cl += [(f"{a} is not the {z2}.", lambda C, J, a=a, z2=z2: J[a] != z2), (f"The {z2} does not live in {b}.", lambda C, J, b=b, z2=z2: not any(C[p] == b and J[p] == z2 for p in C))]
    W = [(dict(zip(n, x)), dict(zip(n, y))) for x in itertools.permutations(c) for y in itertools.permutations(j)]
    random.shuffle(cl)
    cl.sort(key=lambda x: "not" not in x[0])
    ok = lambda S: sum(all(f(C, J) for _, f in S) for C, J in W)
    S = []
    for z in cl:
        if ok(S + [z]) < ok(S):
            S.append(z)
        if ok(S) == 1:
            break
    for z in list(S):
        if ok([y for y in S if y is not z]) == 1:
            S.remove(z)
    random.shuffle(S)
    q = f"{join(n)} live in {join(sorted(c))}, one in each city, and one is a {sorted(j)[0]}, one a {sorted(j)[1]} and one a {sorted(j)[2]}.".replace("a engineer", "an engineer") + "\n" + "\n".join(f"{i}. {s}" for i, (s, _) in enumerate(S, 1)) + "\n"
    a, b, z = pick(P)
    t = pick(["job", "city", "who"])
    if t == "job":
        return R("who_is_where", "word", q + f"What is {a}'s job?", z, 3)
    if t == "city":
        return R("who_is_where", "word", q + f"In which city does {a} live?", b, 3)
    return R("who_is_where", "name", q + f"Who is the {z}?", a, 3)


MORE = [water_jugs, bridge_torch, knight_moves, take_game, coin_change, knapsack, project_time, meeting_rooms, free_slot, rumour, route_count, map_colour, sudoku4, cryptarithm, missing_digit, list_ops, robot_program, cards, lift, cycle_state,
        gears, brackets, turn_degrees, automaton, lockers, hourly_growth, boil_steps, one_false, truth_eval, logic_gates, exactly_k, suff, letter_analogy, digits_pages, matchsticks, mixture, percent_chain, profit, avg_speed, interest, exam_marks,
        think_number, tariff, work_together, average_change, ratio_split, handshakes, squares_grid, roman, base_conv, cipher_rule, word_count, barter, snail_like_tank, coins_total, chinese_rem, number_facts, date_calc, shadows, votes, cut_pieces,
        seating_count, min_moves_sort, weigh, tower_view, magic_ops, grid_sums, who_is_where]
