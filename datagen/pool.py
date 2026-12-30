"""Puzzle pools for self-training (question + verified answer, no solution text) and the evaluation sets.

python -m datagen.pool --out data --n 15000 --rounds 3

Shares follow the hidden test: 30 % given families (official puzzles), 30 % harder versions, 40 % other families.
No held-out family and no evaluation question ever enters a pool.
"""
import argparse
import collections
import gzip
import json
import random

from evaluate import normalize_answer
from .build import HOLDOUT, ok, rd
from .harder import HARD
from .more import MORE
from .novel import NOVEL

# Second held-out group: harder families than HOLDOUT, closer to the difficulty of the organisers' unseen split.
HOLDOUT2 = {"mini_sudoku", "cryptarithm", "list_ops", "exactly_k", "project_time", "knapsack", "truth_eval", "state_machine", "route_count", "card_pile", "speed", "mixture", "coin_change", "rumour"}
KEYS = ("source", "family", "difficulty", "answer_type", "question", "answer")


def valid(r):
    return r and normalize_answer(r["answer"], r["answer_type"]) != "" and len(r["answer"]) <= 64 and len(r["question"]) < 1500


def balanced(gens, n, keep, seen, check, cap_factor=1.25):
    """n puzzles spread evenly over families; families that run out of new puzzles simply stay smaller."""
    out, cnt, fams, dry = [], collections.Counter(), set(), 0
    for g in gens:
        for _ in range(12):
            r = g()
            if r:
                fams.add(r["family"])
    fams = {f for f in fams if keep(f)}
    while len(out) < n:
        r = random.choice(gens)()
        if not r or not keep(r["family"]) or not check(r) or r["question"] in seen:
            continue
        if cnt[r["family"]] >= cap_factor * n / len(fams) + dry // 300:
            dry += 1
            continue
        cnt[r["family"]] += 1
        seen.add(r["question"])
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    ev = rd(f"{a.data}/eval_local.jsonl")
    dev = rd(f"{a.data}/dev.jsonl")
    # ---- evaluation: the 600 local puzzles, the second held-out group, BIG-Bench-Hard, and all official dev puzzles
    random.seed(777)
    E = [dict(id=r["id"], set={"seen": "seen", "harder": "harder", "unseen": "held"}[r["split"]], **{k: r[k] for k in KEYS[1:]}) for r in ev]
    seen, cnt = {r["question"] for r in ev}, collections.Counter()
    while min(cnt[f] for f in HOLDOUT2) < 15:
        r = random.choice(MORE)()
        if valid(r) and r["family"] in HOLDOUT2 and cnt[r["family"]] < 15 and r["question"] not in seen:
            cnt[r["family"]] += 1
            seen.add(r["question"])
            E.append(dict(id=f"h2_{len(E):04d}", set="held2", **{k: r[k] for k in KEYS[1:]}))
    E += [dict(id=r["id"], set="bbh", **{k: r[k] for k in KEYS[1:]}) for r in rd(f"{a.data}/eval_bbh.jsonl")]
    with open(f"{a.out}/eval_sets.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in E)
    print("evaluation", collections.Counter(r["set"] for r in E))
    seen |= {r["question"] for r in dev} | {r["question"] for r in E}
    # ---- training pools
    random.seed(a.seed)
    official = rd(f"{a.data}/train.jsonl.gz")
    random.shuffle(official)
    by = collections.defaultdict(list)
    for r in official:
        if r["question"] not in seen:
            by[(r["family"], r["difficulty"])].append(r)
    for rd_ in range(1, a.rounds + 1):
        n1 = int(.3 * a.n)
        P = [dict(r, source="official") for i in range(n1) for k in [sorted(by)[i % len(by)]] if by[k] for r in [by[k].pop()]]
        fams = list(HARD)
        while len(P) < 2 * n1:
            r = random.choice(HARD[fams[len(P) % len(fams)]])()
            if r and ok(r, 4000) and r["question"] not in seen:
                seen.add(r["question"])
                P.append(dict(r, source="harder"))
        P += [dict(r, source="novel") for r in balanced(NOVEL + MORE, a.n - len(P), lambda f: f not in HOLDOUT | HOLDOUT2, seen, valid)]
        random.shuffle(P)
        P = [dict(id=f"r{rd_}_{i:05d}", **{k: r[k] for k in KEYS}) for i, r in enumerate(P)]
        assert not {r["family"] for r in P} & (HOLDOUT | HOLDOUT2)
        with gzip.GzipFile(f"{a.out}/pool_r{rd_}.jsonl.gz", "wb", mtime=0) as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in P).encode())
        c = collections.Counter(r["family"] for r in P if r["source"] == "novel")
        print("round", rd_, collections.Counter(r["source"] for r in P), len(c), "novel families, smallest", c.most_common()[-3:], "largest", c.most_common(2))


if __name__ == "__main__":
    main()
