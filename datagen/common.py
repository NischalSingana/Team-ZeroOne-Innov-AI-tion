"""Shared helpers: names, formatting, and a small constraint engine that also writes the reasoning."""
import itertools
import random
from fractions import Fraction

HINT = {
    "name": "Answer with just the name.", "integer": "Answer with just the integer.",
    "decimal": "Answer with just the number, rounded to 2 decimal places if needed.",
    "day": "Answer with just the day of the week.",
    "direction": "Answer with just the direction (e.g. North, South-West).",
    "word": "Answer with just the word.", "sequence": "Answer with just the term, no spaces.",
    "time": "Answer in 24-hour HH:MM format.",
}
MALE = "Aarav Aditya Arjun Dev Farhan Gaurav Harsh Imran Ishaan Kabir Karthik Manav Nikhil Omkar Pranav Rahul Ravi Rohan Siddharth Suresh Tarun Varun Vikram Yash Amit Deepak Sanjay Mohan Rakesh Vivek Adam Ben Carl David Ethan Frank George Henry Ivan Jack Kevin Leo Martin Noah Oscar Paul Robert Sam Tom Victor Omar Yusuf Chen Hiro Mateo Lucas Ajay Naveen Kiran Tejas".split()
FEMALE = "Aditi Ananya Asha Bhavna Diya Divya Gauri Harini Isha Kavya Lakshmi Leela Meera Nisha Pooja Priya Riya Shreya Sneha Swati Tanvi Zoya Anjali Neha Rekha Sunita Geeta Komal Alice Bella Clara Daisy Emma Fiona Grace Hannah Irene Julia Karen Laura Maria Nora Olivia Paula Rachel Sara Tina Wendy Fatima Amina Mei Yuki Sofia Elena Radha Sita Pallavi Trisha".split()
ALL = MALE + FEMALE
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def names(k):
    """k names with distinct initials where possible."""
    while True:
        s = random.sample(ALL, k)
        if k > 9 or len({x[0] for x in s}) == k or random.random() < 0.15:
            return s


def nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def join(xs, w="and"):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {w} " + xs[-1]


def num(x):
    """Exact number -> at most 2 decimals, half-up."""
    x = Fraction(x)
    s = -1 if x < 0 else 1
    c = int(abs(x) * 100 + Fraction(1, 2))
    a, b = divmod(c, 100)
    t = f"{a}.{b:02d}".rstrip("0").rstrip(".")
    return ("-" if s < 0 and t != "0" else "") + t


def hm(m):
    m %= 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def row(fam, atype, q, steps, ans, hint=None, diff=2):
    if isinstance(steps, str):
        steps = [steps]
    return dict(family=fam, difficulty=diff, answer_type=atype, question=f"{q} {hint or HINT[atype]}",
                answer=str(ans), solution="\n".join(steps) + f"\nANSWER: {ans}")


pick, rint = random.choice, random.randint


# ---------------------------------------------------------------- one-slot-per-person constraint puzzles
class Clue:
    def __init__(self, people, pred, text):
        self.people, self.pred, self.text = people, pred, text

    def possible(self, pos, free):
        """Can this clue still be satisfied given the partial placement `pos`?"""
        open_ = [p for p in self.people if p not in pos]
        if not open_:
            return self.pred(*[pos[p] for p in self.people])
        for c in itertools.permutations(free, len(open_)):
            d = dict(zip(open_, c))
            if self.pred(*[pos.get(p, d.get(p)) for p in self.people]):
                return True
        return False


def deduce(people, slots, clues, slot, pos=None, depth=0):
    """Human-style elimination. Returns (pos, lines), or (None, lines) on contradiction, or None if stuck."""
    pos, L = dict(pos or {}), []
    while len(pos) < len(people):
        free = [s for s in slots if s not in pos.values()]
        todo = [p for p in people if p not in pos]
        if len(todo) == 1:
            L.append(f"Only {slot} {free[0]} is still free, so it goes to {todo[0]}.")
            pos[todo[0]] = free[0]
            for i, c in enumerate(clues, 1):
                if not c.possible(pos, []):
                    return None, L + [f"But this breaks clue {i}."]
            break
        table, best = {}, None
        for p in todo:
            bad = {}
            for s in free:
                q = {**pos, p: s}
                fr = [x for x in free if x != s]
                for i, c in enumerate(clues, 1):
                    if (p in c.people) and not c.possible(q, fr):
                        bad[s] = i
                        break
            table[p] = bad
            ok = [s for s in free if s not in bad]
            if not ok:
                return None, L + [f"But then no {slot} is left for {p}."]
            if len(ok) == 1:
                cost = len(set(bad.values())) * 10 + len(bad)
                if best is None or cost < best[0]:
                    best = (cost, p, ok[0], bad)
        if best:
            _, p, s, bad = best
            by = {}
            for x, i in bad.items():
                by.setdefault(i, []).append(x)
            if not bad:
                L.append(f"{p} takes {slot} {s}.")
            elif len(by) == 1:
                i = next(iter(by))
                L.append(f"By clue {i}, {p} can only be in {slot} {s}.")
            else:
                why = "; ".join(f"clue {i} rules out {join(v)}" for i, v in sorted(by.items()))
                L.append(f"{p}: free {slot}s are {join(free)}; {why}. So {p} is in {slot} {s}.")
            pos[p] = s
            continue
        hit = None
        for s in free:
            ok = [p for p in todo if s not in table[p]]
            if not ok:
                return None, L + [f"But then nobody can take {slot} {s}."]
            if len(ok) == 1 and (hit is None):
                hit = (s, ok[0])
        if hit:
            s, p = hit
            L.append(f"Who can take {slot} {s}? " + "; ".join(f"not {o} (clue {table[o][s]})" for o in todo if o != p) + f". So {p} is in {slot} {s}.")
            pos[p] = s
            continue
        if depth >= 1:
            return None if depth > 1 else "stuck"
        p = min(todo, key=lambda p: len(free) - len(table[p]))
        ok = [s for s in free if s not in table[p]]
        if len(ok) > 3:
            return "stuck"
        good = None
        L.append(f"{p} can only be in {slot} {join(ok, 'or')}. Test each.")
        for s in ok:
            r = deduce(people, slots, clues, slot, {**pos, p: s}, depth + 1)
            if r == "stuck" or r is None:
                return "stuck"
            q, l2 = r
            if q is None:
                L.append(f"Case {p} in {slot} {s}: " + " ".join(l2) + " Contradiction.")
            else:
                if good:
                    return "stuck"
                good = (q, s, l2)
        if not good:
            return None, L
        L.append(f"Case {p} in {slot} {good[1]}: " + " ".join(good[2]) + " This works.")
        return good[0], L
    return pos, L


def n_solutions(people, slots, clues, cap=2):
    """Backtracking count (independent check of uniqueness)."""
    cnt, pos = 0, {}
    order = sorted(people, key=lambda p: -sum(p in c.people for c in clues))

    def rec(k):
        nonlocal cnt
        if cnt >= cap:
            return
        if k == len(order):
            cnt += 1
            return
        for s in slots:
            if s in pos.values():
                continue
            pos[order[k]] = s
            if all(c.pred(*[pos[p] for p in c.people]) for c in clues
                   if order[k] in c.people and all(p in pos for p in c.people)):
                rec(k + 1)
            del pos[order[k]]
    rec(0)
    return cnt


def make_csp(people, slots, truth, clue_fn, slot, max_clues=9):
    """Add random true clues until unique, prune the redundant ones, then deduce."""
    clues, seen = [], set()
    for _ in range(60):
        c = clue_fn(truth)
        if c is None or c.text in seen or any(set(c.people) == set(d.people) for d in clues):
            continue
        assert c.pred(*[truth[p] for p in c.people]), c.text
        seen.add(c.text)
        clues.append(c)
        if len(clues) >= 3 and n_solutions(people, slots, clues) == 1:
            break
    else:
        return None
    for c in list(clues):
        if random.random() < 0.8:
            r = [d for d in clues if d is not c]
            if n_solutions(people, slots, r) == 1:
                clues = r
    if len(clues) > max_clues:
        return None
    random.shuffle(clues)
    r = deduce(people, slots, clues, slot)
    if r in ("stuck", None) or r[0] is None:
        return None
    assert r[0] == truth
    return clues, r[1]
