"""Third group of puzzle families, added for the second practice run: question and exactly computed answer only.

Every answer comes from a simulation, a brute-force search or a closed form. None of these families is close to a
held-out one.
"""
import collections
import itertools
from fractions import Fraction as Fr

from .common import DAYS, FEMALE, MALE, NUM, hm, join, names, num, pick, random, rint
from .more import ALPHA, R, WORDS

LONG = ("CARPENTER PAINTING MOUNTAIN ELEPHANT TRIANGLE COMPUTER HOSPITAL NOTEBOOK TELEPHONE BREAKFAST KEYBOARD CALENDAR ENVELOPE FESTIVAL GARDENER INSTRUMENT LABORATORY MAGAZINE ORCHESTRA PARLIAMENT RESTAURANT "
        "SANDWICH TELESCOPE UMBRELLA VEGETABLE WATERFALL PASSENGER GEOGRAPHY SCIENTIST DISCOVERY ADVENTURE CHAMPION DIRECTION EDUCATION MECHANIC SATELLITE").split()
SHORT = ("TRAIN RAIN PAINT HEART EARTH TEACH CHEAT REACH PEACH LEMON MELON STONE NOTES PLANT PLANE PANEL ANGLE EAGLE TABLE CABLE STAR TREE BOAT COAT GOAT MOON SPOON SPACE PLACE GRACE TRACE CREAM DREAM STEAM TIGER TIRED RIDER RIVER DRIVE NURSE SCORE CHORE SHORE SHEEP SLEEP CRANE "
         "TONIC TOPIC COMIC MAGIC LOGIC MUSIC PIANO PANIC SATIN STAIN PLATE PETAL METAL LATER ALERT ALTER TOWER WATER WAITER WRITER PAPER PAINTER PLANET CARPET MARKET BASKET CASTLE CATTLE BOTTLE LITTLE NEEDLE CANDLE HANDLE LADDER LETTER BETTER BUTTER RATE TEAR NEAT ANTS NEST SENT CENT DATE IDEA SAND LAND LANE").split()


# ---------------------------------------------------------------- choosing and matching under rules
def team_selection():
    n, k = rint(5, 7), rint(3, 4)
    p, rules, tests = names(n), [], []
    for t in random.sample(["if", "if", "both", "both", "one", "some"], rint(2, 3)):
        a, b = random.sample(range(n), 2)
        if t == "if":
            rules.append(f"If {p[a]} is chosen, then {p[b]} must be chosen too.")
            tests.append(lambda s, a=a, b=b: a not in s or b in s)
        elif t == "both":
            rules.append(f"{p[a]} and {p[b]} cannot both be chosen.")
            tests.append(lambda s, a=a, b=b: not (a in s and b in s))
        elif t == "one":
            rules.append(f"Exactly one of {p[a]} and {p[b]} must be chosen.")
            tests.append(lambda s, a=a, b=b: (a in s) != (b in s))
        else:
            rules.append(f"At least one of {p[a]} and {p[b]} must be chosen.")
            tests.append(lambda s, a=a, b=b: a in s or b in s)
    T = [set(c) for c in itertools.combinations(range(n), k) if all(f(set(c)) for f in tests)]
    if not 2 <= len(T) <= 14:
        return None
    q = f"A team of {NUM[k]} is to be chosen from {NUM[n]} people: {join(p)}. " + " ".join(rules) + " "
    always, never = [i for i in range(n) if all(i in s for s in T)], [i for i in range(n) if not any(i in s for s in T)]
    if len(always) == 1 and random.random() < .5:
        return R("team_selection", "name", q + "Which person is in every possible team?", p[always[0]], 3)
    if len(never) == 1 and random.random() < .5:
        return R("team_selection", "name", q + "Which person can never be in the team?", p[never[0]], 3)
    return R("team_selection", "integer", q + "How many different teams are possible?", len(T), 3)


def secret_gifts():
    n = rint(4, 5)
    p = names(n)
    D = [g for g in itertools.permutations(range(n)) if all(g[i] != i for i in range(n))]
    g, clues = pick(D), []
    left = D
    for _ in range(30):
        t, (a, b, c) = pick(["not", "or", "chain", "not"]), random.sample(range(n), 3)
        if t == "not" and g[a] != b:
            s, f = f"{p[a]} did not give a present to {p[b]}.", lambda h, a=a, b=b: h[a] != b
        elif t == "or" and g[a] in (b, c):
            s, f = f"{p[a]} gave a present to {p[b]} or to {p[c]}.", lambda h, a=a, b=b, c=c: h[a] in (b, c)
        elif t == "chain" and g[g[a]] == b:
            s, f = f"The person who got {p[a]}'s present gave a present to {p[b]}.", lambda h, a=a, b=b: h[h[a]] == b
        else:
            continue
        new = [h for h in left if f(h)]
        if len(new) < len(left):
            clues.append((s, f))
            left = new
        if len(left) == 1:
            break
    if len(left) != 1 or len(clues) > 7:
        return None
    for x in clues[:]:                                # drop clues that are not needed
        rest = [y for y in clues if y is not x]
        if sum(all(f(h) for _, f in rest) for h in D) == 1:
            clues = rest
    random.shuffle(clues)
    a = rint(0, n - 1)
    q = f"{NUM[n].capitalize()} friends, {join(p)}, exchanged presents. Each of them gave exactly one present and received exactly one, and nobody gave a present to themselves. " + " ".join(s for s, _ in clues) + " "
    if random.random() < .5:
        return R("secret_gifts", "name", q + f"Who received {p[a]}'s present?", p[g[a]], 3)
    return R("secret_gifts", "name", q + f"Who gave a present to {p[a]}?", p[g.index(a)], 3)


def password_rules():
    def make():
        L = rint(6, 9)
        return "".join(pick("BCDFGHJKLMNPRSTVWXYZ" if random.random() < .62 else "23456789") for _ in range(L))
    L, k = rint(6, 9), rint(1, 4)
    pool = [("has exactly %d characters" % L, lambda s: len(s) == L), ("contains exactly %d digit%s" % (k, "s" if k > 1 else ""), lambda s: sum(c.isdigit() for c in s) == k), ("starts with a letter", lambda s: s[0].isalpha()), ("starts with a digit", lambda s: s[0].isdigit()),
            ("ends with a digit", lambda s: s[-1].isdigit()), ("ends with a letter", lambda s: s[-1].isalpha()), ("does not use any character twice", lambda s: len(set(s)) == len(s)), ("has no two digits next to each other", lambda s: not any(a.isdigit() and b.isdigit() for a, b in zip(s, s[1:]))),
            ("contains more letters than digits", lambda s: sum(c.isalpha() for c in s) > sum(c.isdigit() for c in s)), ("has digits that add up to an even number", lambda s: sum(int(c) for c in s if c.isdigit()) % 2 == 0)]
    r = random.sample(pool, rint(3, 4))
    if {"starts with a letter", "starts with a digit"} <= {x[0] for x in r} or {"ends with a digit", "ends with a letter"} <= {x[0] for x in r}:
        return None
    good, near = None, []
    for _ in range(3000):
        s = make()
        m = sum(f(s) for _, f in r)
        if m == len(r) and not good:
            good = s
        elif m == len(r) - 1 and s not in near:
            near.append(s)
        if good and len(near) >= 4:
            break
    if not good or len(near) < 4:
        return None
    o = [good] + near[:4]
    random.shuffle(o)
    return R("password_rules", "sequence", f"A password is accepted only if it {join([x[0] for x in r])}. Which one of these passwords is accepted: {join(o, 'or')}?", good, 2, "Answer with just the password.")


# ---------------------------------------------------------------- step-by-step simulations
def bank_queue():
    n, c = rint(5, 8), rint(2, 3)
    p, t = names(n), [rint(2, 12) for _ in range(n)]
    free, rec = [0] * c, []
    for x in t:
        i = min(range(c), key=lambda j: (free[j], j))
        rec.append((i + 1, free[i]))
        free[i] += x
    q = (f"When a bank opens, {NUM[n]} customers are waiting in one queue in this order: {join(p)}. They need {join(t)} minutes of service, in the same order. There are {NUM[c]} counters, numbered 1 to {c}, all free at the start. "
         "The first person in the queue always goes to the next counter that becomes free, and if several are free, to the one with the lowest number. ")
    k, i = pick(["end", "end", "counter", "wait"]), rint(c, n - 1)
    if k == "end":
        return R("bank_queue", "integer", q + "How many minutes after opening are all the customers finished?", max(free), 3)
    if k == "counter":
        return R("bank_queue", "integer", q + f"At which counter is {p[i]} served?", rec[i][0], 3)
    return R("bank_queue", "integer", q + f"How many minutes does {p[i]} wait before being served?", rec[i][1], 3)


def coin_turns():
    n = rint(6, 11)
    s = [rint(0, 1) for _ in range(n)]
    t, st = s[:], []
    for _ in range(rint(3, 5)):
        k = pick(["range", "range", "every", "pair", "all"])
        if k == "range":
            a = rint(1, n - 2)
            b = rint(a + 1, n)
            I, w = range(a, b + 1), f"turn over coins {a} to {b}"
        elif k == "every":
            m = pick([2, 3])
            I, w = range(m, n + 1, m), f"turn over every {'second' if m == 2 else 'third'} coin, starting with coin {m}"
        elif k == "pair":
            a, b = sorted(random.sample(range(1, n + 1), 2))
            I, w = (a, b), f"turn over coins {a} and {b}"
        else:
            I, w = range(1, n + 1), "turn over all the coins"
        if st and st[-1] == w:
            return None
        st.append(w)
        for i in I:
            t[i - 1] ^= 1
    f = pick([0, 1])
    return R("coin_turns", "integer", f"{n} coins lie in a row, numbered 1 to {n} from left to right. They show " + ", ".join("heads" if x else "tails" for x in s) + ". Do the following steps in order: " + "; ".join(f"({i + 1}) {w}" for i, w in enumerate(st)) + f". How many coins show {'heads' if f else 'tails'} at the end?", t.count(f), 2 + (len(st) > 3))


def letter_grid():
    n = rint(3, 4)
    L = random.sample(ALPHA[1:], n * n)
    g = [L[i * n:(i + 1) * n] for i in range(n)]
    h, st = [r[:] for r in g], []
    for _ in range(rint(2, 3)):
        k = pick(["cw", "ccw", "half", "mirror", "flip", "rows", "cols", "right"])
        a, b = sorted(random.sample(range(n), 2))
        if k == "cw":
            h, w = [list(r) for r in zip(*h[::-1])], "turn the whole grid 90 degrees clockwise"
        elif k == "ccw":
            h, w = [list(r) for r in zip(*h)][::-1], "turn the whole grid 90 degrees anticlockwise"
        elif k == "half":
            h, w = [r[::-1] for r in h[::-1]], "turn the whole grid by 180 degrees"
        elif k == "mirror":
            h, w = [r[::-1] for r in h], "reverse the order of the letters in every row"
        elif k == "flip":
            h, w = h[::-1], "reverse the order of the rows, so that the top row becomes the bottom row"
        elif k == "rows":
            h[a], h[b] = h[b], h[a]
            w = f"swap row {a + 1} and row {b + 1}"
        elif k == "cols":
            for r in h:
                r[a], r[b] = r[b], r[a]
            w = f"swap column {a + 1} and column {b + 1}"
        else:
            h, w = [r[-1:] + r[:-1] for r in h], "move the letters of every row one place to the right, the last letter going to the front of its row"
        st.append(w)
    r, c = rint(0, n - 1), rint(0, n - 1)
    return R("letter_grid", "word", f"A grid has {NUM[n]} rows and {NUM[n]} columns of letters. From top to bottom the rows are: " + "; ".join(" ".join(x) for x in g) + ". Do the following steps in order: " + "; ".join(f"({i + 1}) {w}" for i, w in enumerate(st)) + f". Which letter is then in row {r + 1}, column {c + 1}? Rows are counted from the top and columns from the left.", h[r][c], 3, "Answer with just the letter.")


def spiral_grid():
    n, m = rint(4, 6), rint(4, 6)
    g, r, c, d = {}, 0, 0, 0
    for k in range(1, n * m + 1):
        g[(r, c)] = k
        a, b = r + (0, 1, 0, -1)[d], c + (1, 0, -1, 0)[d]
        if not (0 <= a < n and 0 <= b < m) or (a, b) in g:
            d = (d + 1) % 4
            a, b = r + (0, 1, 0, -1)[d], c + (1, 0, -1, 0)[d]
        r, c = a, b
    r, c = rint(1, n - 2), rint(1, m - 2)
    return R("spiral_grid", "integer", f"The numbers 1, 2, 3, … are written into a grid with {n} rows and {m} columns along a spiral: start in the top left corner, go right along the top row, then down, then left, then up, and keep turning inwards without entering a filled square. Which number is in row {r + 1}, column {c + 1}? Rows are counted from the top and columns from the left.", g[(r, c)], 3)


def snake_seats():
    n, m = rint(5, 12), rint(4, 9)
    pos = {}
    for r in range(n):
        for c in range(m):
            pos[(r, c if r % 2 == 0 else m - 1 - c)] = r * m + c + 1
    k = pick(["behind", "front", "two"])
    r, c = rint(1, n - 3), rint(0, m - 1)
    q = f"A hall has {n} rows with {m} seats each. The seats are numbered in a snake pattern: row 1, at the front, has seats 1 to {m} from left to right, row 2 continues with seats {m + 1} to {2 * m} from right to left, row 3 goes from left to right again, and so on. "
    if k == "behind":
        return R("snake_seats", "integer", q + f"Which seat is directly behind seat {pos[(r, c)]}, in the next row?", pos[(r + 1, c)], 2)
    if k == "front":
        return R("snake_seats", "integer", q + f"Which seat is directly in front of seat {pos[(r, c)]}, one row closer to the front?", pos[(r - 1, c)], 2)
    return R("snake_seats", "integer", q + f"In which position from the left is seat {pos[(r, c)]} in its row?", c + 1, 2)


def ladder_game():
    n, m = rint(4, 6), rint(6, 11)
    b = [rint(1, n - 1) for _ in range(m)]
    if any(x == y for x, y in zip(b, b[1:])):
        return None
    s = x = rint(1, n)
    used = 0
    for i in b:
        if x in (i, i + 1):
            x, used = (i + 1 if x == i else i), used + 1
    if used < 3:
        return None
    return R("ladder_game", "integer", f"{NUM[n].capitalize()} vertical lines are numbered 1 to {n} from left to right. Horizontal bars connect neighbouring lines. From top to bottom the bars connect the lines " + ", ".join(f"{i}–{i + 1}" for i in b) + f". A marble starts at the top of line {s} and rolls down. Whenever it reaches a bar that touches its line, it must cross the bar to the other line and continue down from there. On which line does it reach the bottom?", x, 3)


def runoff_vote():
    k = rint(3, 4)
    p = names(k)
    G = [(rint(3, 16), random.sample(range(k), k)) for _ in range(rint(4, 5))]
    if len({tuple(o) for _, o in G}) < len(G):
        return None
    alive, first = set(range(k)), None
    while len(alive) > 1:
        c = {i: 0 for i in alive}
        for v, o in G:
            c[next(i for i in o if i in alive)] += v
        if first is None:
            first = max(c, key=c.get)
            if list(c.values()).count(c[first]) > 1:
                return None
        lo = min(c.values())
        if list(c.values()).count(lo) > 1:
            return None
        alive.discard(min(c, key=c.get))
    w = alive.pop()
    if w == first and random.random() < .6:
        return None
    return R("runoff_vote", "name", f"{NUM[k].capitalize()} candidates, {join(p)}, stand in an election. Every voter ranks all of them. " + " ".join(f"{v} voters rank them {' > '.join(p[i] for i in o)}." for v, o in G) + " In each round, every vote counts for its highest-ranked candidate who is still in the race, and the candidate with the fewest votes is removed. This goes on until one candidate is left. Who wins?", p[w], 3)


def chore_turns():
    k = rint(3, 5)
    p, s, rest = names(k), rint(0, 6), rint(0, 6)
    if rest == s:
        return None
    n = rint(12, 45)
    i, w = 0, None
    for d in range(1, n + 1):
        if (s + d - 1) % 7 == rest:
            w = None
            continue
        w = p[i % k]
        i += 1
    if w is None:
        return None
    return R("chore_turns", "name", f"{join(p)} take turns washing the dishes, one person per day and always in this order. {p[0]} starts on a {DAYS[s]}, which is day 1. Nobody washes dishes on {DAYS[rest]}s; the person whose turn it would be simply does it on the next day, and the order continues from there. Who washes the dishes on day {n}?", w, 3)


# ---------------------------------------------------------------- time
def clock_angle():
    h, m = rint(1, 12), rint(0, 59)
    a = abs(Fr(60 * (h % 12) + m, 2) - 6 * m)
    a = min(a, 360 - a)
    if a in (0, 180) and random.random() < .8:
        return None
    return R("clock_angle", "decimal", f"What is the smaller angle, in degrees, between the hour hand and the minute hand of a clock at {h}:{m:02d}? The hour hand moves steadily between the hour marks.", num(a), 2)


def faulty_clock():
    r, s, k = pick([2, 3, 4, 5, 6, 8, 10, 12]), rint(5, 12), rint(2, 11)
    g = pick([1, -1])
    shown, true = 60 * s + k * (60 + g * r), 60 * (s + k)
    if max(shown, true) >= 24 * 60:
        return None
    q = f"A clock {'gains' if g > 0 else 'loses'} {r} minutes in every hour of correct time. It is set to the correct time at {hm(60 * s)}. "
    if random.random() < .65:
        return R("faulty_clock", "time", q + f"Later on the same day the clock shows {hm(shown)}. What is the correct time at that moment?", hm(true), 3)
    return R("faulty_clock", "time", q + f"What does the clock show when the correct time is {hm(true)} on the same day?", hm(shown), 2)


def palindrome_time():
    t = rint(0, 1300)
    x = t + 1
    while hm(x).replace(":", "") != hm(x).replace(":", "")[::-1]:
        x += 1
        if x >= 1440:
            return None
    q = f"A 24-hour digital clock shows the time as HH:MM. It is now {hm(t)}. "
    if random.random() < .6:
        return R("palindrome_time", "time", q + "What is the next time at which its four digits read the same forwards and backwards?", hm(x), 2)
    return R("palindrome_time", "integer", q + "In how many minutes will its four digits next read the same forwards and backwards?", x - t, 2)


def connections():
    a, i, r = 60 * rint(5, 10) + 5 * rint(0, 11), pick([10, 12, 15, 20, 25, 30, 40]), rint(12, 58)
    b, j, u = 60 * rint(5, 10) + 5 * rint(0, 11), pick([10, 15, 20, 25, 30, 35, 40, 45]), rint(18, 95)
    w, x = rint(3, 12), a + rint(5, 170)
    y = a + -(-(x - a) // i) * i
    z = y + r + w
    if z <= b:
        return None
    t = b + -(-(z - b) // j) * j
    return R("connections", "time", f"Buses leave the village every {i} minutes, the first one at {hm(a)}, and take {r} minutes to the station. Trains leave the station every {j} minutes, the first one at {hm(b)}, and take {u} minutes to the city. Changing from the bus to the train takes {w} minutes. "
             f"{names(1)[0]} reaches the village bus stop at {hm(x)}. A bus or train can still be caught if one arrives exactly at its departure time. What is the earliest possible arrival time in the city?", hm(t + u), 3)


# ---------------------------------------------------------------- numbers in a story
def boat_trips():
    c, k = rint(2, 5), rint(5, 24)
    if k <= c:
        return None
    return R("boat_trips", "integer", f"{k} people want to cross a river. They have one boat that holds at most {NUM[c]} people, and at least one person must row it on every crossing, in either direction. Everyone can row. What is the smallest number of crossings needed to bring everyone to the other side? Count every trip in either direction as one crossing.", 2 * -(-(k - c) // (c - 1)) + 1, 3)


def money_left():
    F = [Fr(1, 2), Fr(1, 3), Fr(1, 4), Fr(2, 5), Fr(3, 4), Fr(1, 5), Fr(2, 3), Fr(3, 8), Fr(1, 6), Fr(3, 5)]
    n, y = rint(2, 3), 10 * rint(3, 60)
    p, x, st = names(1)[0], Fr(y), []
    what = random.sample(["books", "food", "a gift", "clothes", "bus tickets", "a game"], n + 1)
    for i in range(n):
        f, e = pick(F), 10 * rint(1, 30) if random.random() < .4 else 0
        x = (x + e) / (1 - f)
        st.append((f, e, what[i]))
    if x.denominator != 1 or x > 20000:
        return None
    st = st[::-1]
    s = "; then ".join(f"{f.numerator}/{f.denominator} of {'the money' if i == 0 else 'what was left'} on {w}" + (f" and another ₹{e} on the same day" if e else "") for i, (f, e, w) in enumerate(st))
    return R("money_left", "integer", f"{p} went shopping and spent {s}. After that, ₹{y} was left. How many rupees did {p} have at the start?", int(x), 3)


def linear_scale():
    a, b, c, d = pick([0, 5, 10, 20, -10]), pick([50, 80, 100, 110, 130]), pick([0, 15, 20, 30, 40]), pick([60, 90, 140, 160, 180, 200])
    p = rint(a + 1, b + 40)
    v = c + Fr((p - a) * (d - c), b - a)
    if v.denominator != 1 or p == b:
        return None
    x, y = random.sample(["Alpha", "Beta", "Gamma", "Delta", "Omega", "Sigma"], 2)
    return R("linear_scale", "integer", f"On the {x} temperature scale, water freezes at {a} degrees and boils at {b} degrees. On the {y} scale, it freezes at {c} degrees and boils at {d} degrees. Both scales are evenly divided. A thermometer shows {p} degrees on the {x} scale. What is this temperature on the {y} scale?", int(v), 2)


def compare_fractions():
    k, base = rint(4, 5), Fr(rint(2, 8), rint(9, 13))
    L = []
    while len(L) < k:
        b = rint(5, 29)
        a = round(base * b) + pick([-1, 0, 0, 1])
        if 0 < a < b and Fr(a, b).denominator == b and all(Fr(a, b) != Fr(*z) for z in L):
            L.append((a, b))
    o = sorted(range(k), key=lambda i: Fr(*L[i]))
    w, i = pick([("largest", o[-1]), ("smallest", o[0]), ("second largest", o[-2]), ("second smallest", o[1])])
    return R("compare_fractions", "integer", "Here is a list of fractions: " + ", ".join(f"{a}/{b}" for a, b in L) + f". At which position in the list is the {w} one? The first fraction is at position 1.", i + 1, 2)


def best_buy():
    n, k = rint(11, 40), rint(3, 4)
    s = random.sample(["Anand Stores", "City Mart", "Green Shop", "Lotus Bazaar", "Metro Traders", "Sunrise Shop"], k)
    O = [(rint(3, 9), 5 * rint(6, 30), 10 * rint(0, 5)) for _ in range(k)]
    C = [-(-n // z) * c + d for z, c, d in O]
    if C.count(min(C)) > 1 or max(C) > 2.2 * min(C):
        return None
    q = f"A school needs {n} notebooks. " + " ".join(f"{x} sells packs of {z} for ₹{c} each" + (f" and charges ₹{d} for delivery of the whole order." if d else " with free delivery.") for x, (z, c, d) in zip(s, O)) + " Packs cannot be split, and the whole order must come from one shop. "
    if random.random() < .5:
        return R("best_buy", "integer", q + "What is the lowest possible total cost in rupees?", min(C), 3)
    return R("best_buy", "word", q + "Which shop is the cheapest?", s[C.index(min(C))], 3, "Answer with just the name of the shop.")


def shop_offer():
    p, k, n = 10 * rint(5, 60), rint(2, 4), rint(5, 16)
    t, d = 100 * rint(5, 40), pick([5, 10, 15, 20, 25])
    b = (n - n // (k + 1)) * p
    if b == t:
        return None
    x = Fr(b) * (100 - d) / 100 if b > t else Fr(b)
    return R("shop_offer", "decimal", f"Shirts cost ₹{p} each. For every {NUM[k]} shirts you pay for, you get one more shirt free. If the bill after this offer is more than ₹{t}, a further {d}% is taken off the whole bill. {names(1)[0]} takes home {n} shirts and pays as little as possible. How many rupees is that?", num(x), 3)


def escalator():
    N, v = rint(30, 90), pick([Fr(1, 2), Fr(1), Fr(3, 2), Fr(2)])
    t, u = random.sample(range(8, 41, 2), 2)
    a, b = N - v * t, N - v * u
    if min(a, b) < 6 or a.denominator != 1 or b.denominator != 1:
        return None
    p, q = names(2)
    return R("escalator", "integer", f"An escalator moves upwards at a steady speed. {p} walks up on it, taking {a} steps, and reaches the top after {t} seconds. {q} walks up the same escalator, taking {b} steps, and reaches the top after {u} seconds. How many steps would each of them have to climb if the escalator stood still?", N, 3)


def round_track():
    v, w = sorted(random.sample(range(2, 13), 2), reverse=True)
    same = random.random() < .5
    k = rint(5, 60)
    L = k * ((v - w) if same else (v + w))
    if not 100 <= L <= 1000:
        return None
    p, q = names(2)
    s = f"{p} and {q} start running at the same moment from the same point of a round track that is {L} metres long. {p} runs {v} metres per second and {q} runs {w} metres per second, "
    if same and Fr(v, v - w).denominator == 1 and random.random() < .4:
        return R("round_track", "integer", s + f"both in the same direction. How many full laps has {p} run at the moment when {p} catches up with {q} for the first time?", v // (v - w), 3)
    return R("round_track", "integer", s + (f"both in the same direction. After how many seconds does {p} catch up with {q} for the first time?" if same else "in opposite directions. After how many seconds do they meet for the first time?"), k, 2)


def stair_ways():
    n, S = rint(5, 11), pick([(1, 2), (1, 2), (1, 3), (1, 2, 3), (2, 3)])
    bad = rint(2, n - 2) if random.random() < .5 else None
    w = [1] + [0] * n
    for i in range(1, n + 1):
        w[i] = 0 if i == bad else sum(w[i - s] for s in S if i >= s)
    if not 2 <= w[n] <= 150:
        return None
    return R("stair_ways", "integer", f"A staircase has {n} steps. {names(1)[0]} climbs {join(S, 'or')} steps at a time and must land exactly on the top step." + (f" Step {bad} is broken and must not be used." if bad else "") + " In how many different ways can the staircase be climbed? The order of the moves matters.", w[n], 3)


def candles():
    a, b = sorted(random.sample(range(2, 13), 2))
    k = pick([2, 3, 4])
    t = Fr((k - 1) * a * b, k * b - a)
    if (t * 100).denominator != 1:
        return None
    return R("candles", "decimal", f"Two candles have the same height. One burns down completely in {a} hours, the other in {b} hours, each at a steady rate. Both are lit at the same time. After how many hours is one candle exactly {NUM[k]} times as tall as the other?", num(t), 3)


def three_clubs():
    A, B, C = random.sample(["cricket", "chess", "music", "drama", "painting", "football", "debate"], 3)
    a, b, c, x, y, z, m, n = [rint(1, 14) for _ in range(8)]
    x, y, z, m = x // 2 + 1, y // 2 + 1, z // 2 + 1, m // 3 + 1
    T = a + b + c + x + y + z + m + n
    q = (f"In a class of {T} students, {a + x + y + m} are in the {A} club, {b + x + z + m} in the {B} club and {c + y + z + m} in the {C} club. {x + m} students are in both {A} and {B}, {y + m} in both {A} and {C}, and {z + m} in both {B} and {C}. "
         f"These numbers include the {m} student{'s' if m > 1 else ''} who {'are' if m > 1 else 'is'} in all three clubs. ")
    s, v = pick([("How many students are in none of the three clubs?", n), ("How many students are in exactly one of the three clubs?", a + b + c), ("How many students are in exactly two of the three clubs?", x + y + z), (f"How many students are only in the {A} club?", a)])
    return R("three_clubs", "integer", q + s, v, 2)


def siblings():
    if random.random() < .5:
        b, g = rint(2, 6), rint(2, 6)
        girl = random.random() < .5
        p = pick(FEMALE if girl else MALE)
        q = f"In a family, {'a girl' if girl else 'a boy'} called {p} has {b - (not girl)} brother{'s' if b - (not girl) > 1 else ''} and {g - girl} sister{'s' if g - girl > 1 else ''}. "
        if random.random() < .5:
            return R("siblings", "integer", q + f"How many sisters does each of {p}'s brothers have?", g, 1)
        return R("siblings", "integer", q + f"How many brothers does each of {p}'s sisters have?", b, 1)
    b, g = rint(2, 9), rint(2, 9)
    x, y = Fr(b - 1, g), Fr(b, g - 1)
    ok = lambda f: f.denominator == 1 and 1 <= f <= 4
    if not ok(x) or not ok(y) or sum(Fr(i - 1, j) == x and Fr(i, j - 1) == y for i in range(1, 40) for j in range(2, 40)) != 1:
        return None
    w = {1: "as many brothers as sisters", 2: "twice as many brothers as sisters", 3: "three times as many brothers as sisters", 4: "four times as many brothers as sisters"}
    return R("siblings", "integer", f"In a family, every boy has {w[int(x)]}, and every girl has {w[int(y)]}. How many children are there in the family?", b + g, 3)


def dice_ways():
    n = pick([2, 3, 3])
    s = rint(n + 2, 6 * n - 2)
    even = random.random() < .3
    v = sum(sum(t) == s and (not even or t[0] % 2 == 0) for t in itertools.product(range(1, 7), repeat=n))
    if not v:
        return None
    c = ["red", "blue", "green"][:n]
    return R("dice_ways", "integer", f"{'Two' if n == 2 else 'Three'} ordinary dice, {join(['one ' + x for x in c])}, are thrown together. In how many different ways can the total be exactly {s}" + (" with an even number on the red die" if even else "") + "? Results that differ in the colour of any number count as different.", v, 2)


# ---------------------------------------------------------------- words and chains
def dominoes():
    m = rint(5, 8)
    v = [rint(0, 6)]
    used = set()
    while len(v) <= m:
        x = rint(0, 6)
        k = tuple(sorted((v[-1], x)))
        if k in used or x == v[-1]:
            if len(used) > 18:
                return None
            if all(tuple(sorted((v[-1], y))) in used or y == v[-1] for y in range(7)):
                return None
            continue
        used.add(k)
        v.append(x)
    if v[0] == v[-1]:
        return None
    D = [(a, b) if random.random() < .5 else (b, a) for a, b in zip(v, v[1:])]
    random.shuffle(D)
    return R("dominoes", "integer", f"You have these {NUM[m]} dominoes: " + ", ".join(f"[{a}|{b}]" for a, b in D) + f". All of them are laid in one straight line so that touching halves always show the same number. Dominoes may be turned around. The left end of the line shows {v[0]}. Which number does the right end show?", v[-1], 3)


def word_letters():
    base = pick(LONG)
    c = collections.Counter(base)
    can = lambda w: not collections.Counter(w) - c
    good, bad = [w for w in SHORT if can(w)], [w for w in SHORT if not can(w) and sum((collections.Counter(w) - c).values()) == 1]
    if not good or len(bad) < 4:
        return None
    o = [pick(good)] + random.sample(bad, 4)
    g = o[0]
    random.shuffle(o)
    return R("word_letters", "word", f"Which one of these words can be written using only letters of the word {base}, using each letter at most as often as it occurs in {base}: {join(o, 'or')}?", g, 2)


def letter_count():
    w = random.sample([x.lower() for x in WORDS + SHORT], rint(5, 9))
    s = " ".join(w)
    l = pick([x for x in set(s) - {" "} if s.count(x) >= 2])
    return R("letter_count", "integer", f'How many times does the letter "{l}" occur in the following list of words: {s}?', s.count(l), 2)


EXTRA = [team_selection, secret_gifts, password_rules, bank_queue, coin_turns, letter_grid, spiral_grid, snake_seats, ladder_game, runoff_vote, chore_turns, clock_angle, faulty_clock, palindrome_time, connections, boat_trips, money_left, linear_scale,
         compare_fractions, best_buy, shop_offer, escalator, round_track, stair_ways, candles, three_clubs, siblings, dice_ways, dominoes, word_letters, letter_count]
