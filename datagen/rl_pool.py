"""Practice pool for reinforcement learning, weighted by how much each puzzle family can still teach.

python -m datagen.rl_pool --stats data/family_rates.json --n 60000 --out data/pool_rl.jsonl.gz

Shares follow the hidden test (30 % given families, 30 % harder, 40 % other). Families that the base model nearly always
solves get few puzzles. Held-out families and evaluation questions never enter.
"""
import argparse
import collections
import gzip
import json
import random

from .build import HOLDOUT, ok, rd
from .harder import HARD
from .more import MORE
from .novel import NOVEL
from .pool import HOLDOUT2, KEYS, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--stats", required=True, help='{"novel/family": success rate of the base model}')
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=31)
    a = ap.parse_args()
    random.seed(a.seed)
    p = json.load(open(a.stats))
    weight = lambda f: (lambda x: 0.12 if x >= .95 else 0.35 if x >= .85 else 1.0)(p.get("novel/" + f, .5))
    seen = {r["question"] for r in rd(f"{a.data}/eval_sets.jsonl")} | {r["question"] for r in rd(f"{a.data}/dev.jsonl")}
    by = collections.defaultdict(list)
    for r in rd(f"{a.data}/train.jsonl.gz"):
        if r["question"] not in seen:
            by[(r["family"], r["difficulty"])].append(r)
    for v in by.values():
        random.shuffle(v)
    n1, P = int(.3 * a.n), []
    keys = sorted(by, key=lambda k: (k[1], k[0]))
    while len(P) < n1:                               # difficulty 2 and 3 twice as often as 1
        k = random.choices(keys, [1 if d == 1 else 2 for _, d in keys])[0]
        if by[k]:
            P.append(dict(by[k].pop(), source="official"))
    fams = list(HARD)
    while len(P) < 2 * n1:
        r = random.choice(HARD[fams[len(P) % len(fams)]])()
        if r and ok(r, 4000) and r["question"] not in seen:
            seen.add(r["question"])
            P.append(dict(r, source="harder"))
    gens, names = NOVEL + MORE, set()
    for g in gens:
        for _ in range(12):
            r = g()
            if r:
                names.add(r["family"])
    names = sorted(names - HOLDOUT - HOLDOUT2)
    W, m = sum(weight(f) for f in names), a.n - len(P)
    quota, cnt, dry = {f: weight(f) / W * m for f in names}, collections.Counter(), 0
    while sum(cnt.values()) < m:
        r = random.choice(gens)()
        if not r or r["family"] not in quota or not valid(r) or r["question"] in seen:
            dry += 1
            continue
        if cnt[r["family"]] >= quota[r["family"]] * (1 + dry / 400000):
            dry += 1
            continue
        cnt[r["family"]] += 1
        seen.add(r["question"])
        P.append(dict(r, source="novel"))
    random.shuffle(P)
    P = [dict(id=f"rl_{i:05d}", **{k: r[k] for k in KEYS}) for i, r in enumerate(P)]
    assert not {r["family"] for r in P} & (HOLDOUT | HOLDOUT2)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in P).encode())
    print(len(P), collections.Counter(r["source"] for r in P), len(cnt), "other families; largest", cnt.most_common(3), "smallest", cnt.most_common()[-4:])


if __name__ == "__main__":
    main()
