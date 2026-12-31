"""Multiple-choice versions of training puzzles: the answer must be the letter of the right option and nothing else.

python -m datagen.multiple_choice --pool data/pool_h2.jsonl.gz --n 1500 --out data/pool_mc.jsonl.gz
"""
import argparse
import collections
import gzip
import json
import random
import re

from .build import HOLDOUT, rd
from .common import ALL, DAYS, hm
from .pool import HOLDOUT2

WINDS = "North North-East East South-East South South-West West North-West".split()
ASK = ["Answer with just the letter of the correct option.", "Answer with only the letter of the right option.", "Which option is right? Answer with just its letter.", "Answer with just the letter."]


def wrong_answers(r, others, rnd):
    a, t = r["answer"], r["answer_type"]
    if t == "integer" and re.fullmatch(r"-?\d+", a):
        v, w = int(a), max(2, abs(int(a)) // 6)
        s = {v + d for d in (-3, -2, -1, 1, 2, 3)} | {v + rnd.randint(-w, w) for _ in range(4)}
        return [str(x) for x in s if x != v and (x >= 0 or v < 0)]
    if t == "decimal":
        try:
            v = float(a)
        except ValueError:
            return []
        s = {round(v * f, 2) for f in (.5, .8, .9, 1.1, 1.25, 1.5, 2)} | {round(v + d, 2) for d in (-1, 1, 2)}
        return [f"{x:.2f}".rstrip("0").rstrip(".") for x in s if x > 0 and abs(x - v) > .004]
    if t == "day":
        return [d for d in DAYS if d != a]
    if t == "direction":
        return [d for d in WINDS if d.lower() != a.lower()]
    if t == "time" and re.fullmatch(r"\d\d:\d\d", a):
        m = int(a[:2]) * 60 + int(a[3:])
        return [hm(m + d) for d in rnd.sample([-90, -60, -30, -20, -15, -10, -5, 5, 10, 15, 20, 30, 45, 60, 90], 6)]
    if t == "name":
        n = [w for w in dict.fromkeys(re.findall(r"[A-Z][a-z]+", r["question"])) if w in ALL and w != a]
        if len(n) >= 2:
            return n
    return [x for x in others if x.lower() != a.lower() and abs(len(x) - len(a)) <= 3]


def multiple_choice(r, others, rnd):
    q = r["question"]
    i = q.rfind(" Answer ")
    if i < 40 or len(q) - i > 160 or "\n" in q[i:]:
        return None
    w = list(dict.fromkeys(wrong_answers(r, others, rnd)))
    k = rnd.randint(3, 5)
    if len(w) < k - 1:
        return None
    o = rnd.sample(w, k - 1) + [r["answer"]]
    rnd.shuffle(o)
    L = "ABCDE"
    f = rnd.choice(["(%s) %s", "(%s) %s", "%s) %s", "%s. %s"])
    lines = [f % (L[j], x) for j, x in enumerate(o)]
    text = "\n".join(lines) if rnd.random() < .75 else "  ".join(lines)
    return dict(r, question=q[:i] + "\n" + rnd.choice(["Options:\n", "Options:\n", "", "Choose one:\n"]) + text + "\n" + rnd.choice(ASK), answer=L[o.index(r["answer"])], answer_type="name", source="choice")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="mc")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    P = [r for f in a.pool for r in rd(f)]
    same = collections.defaultdict(set)
    for r in P:
        same[(r["family"], r["answer_type"])].add(r["answer"])
    by = collections.defaultdict(list)
    for r in P:
        by[r["family"]].append(r)
    out, fams = [], sorted(by)
    for v in by.values():
        rnd.shuffle(v)
    while len(out) < a.n and any(by.values()):
        for f in fams:
            if by[f] and len(out) < a.n:
                r = by[f].pop()
                m = multiple_choice(r, sorted(same[(f, r["answer_type"])]), rnd)
                if m:
                    out.append(dict(m, id=f"{a.prefix}_{r['id']}"))
    rnd.shuffle(out)
    assert not {r["family"] for r in out} & (HOLDOUT | HOLDOUT2)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode())
    print(len(out), "multiple-choice puzzles from", len({r["family"] for r in out}), "families; right letters", dict(sorted(collections.Counter(r["answer"] for r in out).items())))


if __name__ == "__main__":
    main()
