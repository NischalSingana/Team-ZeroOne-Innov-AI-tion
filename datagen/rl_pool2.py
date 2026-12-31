"""Practice pool for the second run: more of what the model still fails, less of what it already solves.

python -m datagen.rl_pool2 --rates data/family_rates_2.json --n 45000 --out data/pool_rl2.jsonl.gz

33 % given families, 24 % harder versions, 43 % other families including the 31 new ones of extra.py. Shares inside each part
follow the success rates of the model that starts the run: families between 7 % and 85 % teach most, because only
puzzles with both right and wrong attempts give a learning signal. The given families that the model already does well keep
a fair share; with fewer of them, a first attempt at this run made the model worse. No held-out family and no evaluation or
test question.
"""
import argparse
import collections
import gzip
import json
import random
import re

from .build import HOLDOUT, ok, rd
from .extra import EXTRA
from .harder import HARD
from .more import MORE
from .novel import NOVEL
from .pool import HOLDOUT2, KEYS, valid

OFFICIAL = {("coding", 1): 15, ("coding", 2): 25, ("coding", 3): 20, ("scheduling", 1): 15, ("scheduling", 2): 22, ("scheduling", 3): 23, ("seating", 1): 15, ("seating", 2): 22, ("seating", 3): 23, ("series", 1): 4, ("series", 2): 14, ("series", 3): 22,
            ("calendar", 1): 4, ("calendar", 2): 12, ("calendar", 3): 19, ("blood", 1): 4, ("blood", 2): 11, ("blood", 3): 15, ("direction", 1): 3, ("direction", 2): 8, ("direction", 3): 9, ("arith", 1): 5, ("arith", 2): 7, ("arith", 3): 8}
HARDER = {"scheduling": 50, "seating": 50, "coding": 15, "series": 35, "calendar": 25, "arith": 20, "blood": 25, "direction": 20}


def weight(x, easy=0.1):
    return easy if x >= .95 else 0.4 if x >= .85 else 1.0 if x >= .07 else 0.5 if x >= .03 else 0.2


def out_of_reach(r):
    """Coding puzzles that mix three hidden steps are solved less than once in a hundred attempts: keep only a few."""
    s = r.get("solution", "")
    return r["family"] == "coding" and (re.search("pposite", s) or (re.search("everse", s) and re.search("sum|number", s)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--rates", required=True, help='{"novel/family": success rate}')
    ap.add_argument("--n", type=int, default=45000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=62)
    ap.add_argument("--easy", type=float, default=0.1, help="weight of families that are almost always solved")
    ap.add_argument("--ban", nargs="*", default=[], help="other pools whose puzzles must not be repeated")
    ap.add_argument("--prefix", default="q2")
    ap.add_argument("--official", help="JSON with other shares for the given families")
    ap.add_argument("--harder", help="JSON with other shares for the harder versions")
    ap.add_argument("--parts", type=float, nargs=2, default=[.33, .24], help="part of the pool for the given families and for their harder versions")
    a = ap.parse_args()
    random.seed(a.seed)
    rate = json.load(open(a.rates))
    off = {tuple([k.split("/")[0], int(k.split("/")[1])]): v for k, v in json.loads(a.official).items()} if a.official else OFFICIAL
    hard = json.loads(a.harder) if a.harder else HARDER
    ban = {r["question"] for f in ("eval_sets", "final_test", "dev", "eval_bbh", "eval_local") for r in rd(f"{a.data}/{f}.jsonl")} | {r["question"] for f in a.ban for r in rd(f)}
    P, by = [], collections.defaultdict(list)
    for r in rd(f"{a.data}/train.jsonl.gz"):
        if r["question"] not in ban and (not out_of_reach(r) or random.random() < .15):
            by[(r["family"], r["difficulty"])].append(r)
    for k, w in off.items():
        v = by[k]
        random.shuffle(v)
        m = min(len(v), round(a.parts[0] * a.n * w / sum(off.values())))
        P += [dict(r, source="official") for r in v[:m]]
    for f, w in hard.items():
        m = round(a.parts[1] * a.n * w / sum(hard.values()))
        while m:
            r = random.choice(HARD[f])()
            if r and r["family"] == f and ok(r, 4000) and r["question"] not in ban:
                ban.add(r["question"])
                P.append(dict(r, source="harder"))
                m -= 1
    gens = collections.defaultdict(list)                       # family -> generators that can make it
    for g in NOVEL + MORE + EXTRA:
        for _ in range(12):
            r = g()
            if r and g not in gens[r["family"]]:
                gens[r["family"]].append(g)
    fams = [f for f in gens if gens[f] and f not in HOLDOUT | HOLDOUT2]
    W = {f: weight(rate.get("novel/" + f, .5), a.easy) for f in fams}
    m, cnt = a.n - len(P), collections.Counter()
    for f in fams:
        want, tries = m * W[f] / sum(W.values()), 0
        while cnt[f] < want and tries < 60 * want + 2000:
            tries += 1
            r = random.choice(gens[f])()
            if r and r["family"] == f and valid(r) and r["question"] not in ban:
                ban.add(r["question"])
                cnt[f] += 1
                P.append(dict(r, source="novel"))
    random.shuffle(P)
    P = [dict(id=f"{a.prefix}_{i:05d}", **{k: r[k] for k in KEYS}) for i, r in enumerate(P)]
    assert not {r["family"] for r in P} & (HOLDOUT | HOLDOUT2)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in P).encode())
    print(len(P), collections.Counter(r["source"] for r in P), len(cnt), "other families; largest", cnt.most_common(4), "smallest", cnt.most_common()[-6:])


if __name__ == "__main__":
    main()
