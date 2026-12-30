"""Data for the first training stage: worked solutions for a few known families, own correct attempts for everything else.

python make_sft.py --pool data/pool_r1.jsonl.gz --gen "gen1/*.gz" --out data/stage1.jsonl.gz

The own attempts keep the model's natural way of reasoning on more than 100 puzzle types while it learns the methods for
the listed families. Output has the format of train_po.py, without wrong attempts.
"""
import argparse
import collections
import glob
import gzip
import json
import random

from datagen.build import gen, rd as read_data
from datagen.harder import HARD
from make_pairs import GUESS, rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worked", default="blood,direction,coding,seating,scheduling", help="families that learn from worked solutions")
    ap.add_argument("--official", type=int, default=1500, help="official worked solutions per listed family")
    ap.add_argument("--harder", type=int, default=1500, help="worked solutions of harder puzzles per listed family")
    ap.add_argument("--per-puzzle", type=int, default=1, help="own correct attempts per solved puzzle")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    W = a.worked.split(",") if a.worked else []
    pool = {r["id"]: r for p in a.pool for r in rd(p)}
    held = {r["question"] for r in rd("data/eval_sets.jsonl")} | {r["question"] for r in rd("data/dev.jsonl")}
    by = collections.defaultdict(list)
    for g in a.gen:
        for p in sorted(glob.glob(g)):
            for x in rd(p):
                by[x["id"]].append(x)
    out, st = [], collections.Counter()
    for i in sorted(by):
        r, X = pool[i], by[i]
        if r["source"] != "novel" and r["family"] in W:
            continue
        C = [x for x in X if x["ok"] and x["fin"] and x["same"] and x["n"] <= a.max_tokens and x["text"].count("ANSWER:") == 1]
        if not C or (str(r["answer"]).lower() in GUESS and sum(x["ok"] for x in X) / len(X) < .6):
            continue
        for x in random.sample(C, min(a.per_puzzle, len(C))):
            out.append(dict(id=i, source=r["source"], family=r["family"], question=r["question"], good=dict(text=x["text"], lp=x["lp"], fin=1), bad=None))
            st["own attempts, " + r["source"]] += 1
    off = collections.defaultdict(list)
    for r in read_data("data/train.jsonl.gz"):
        if r["family"] in W and r["question"] not in held:
            off[r["family"]].append(r)
    add = lambda r, s: out.append(dict(id=f"w{len(out)}", source=s, family=r["family"], question=r["question"], good=dict(text=r["solution"], lp=0.0, fin=1), bad=None))
    for f in W:
        for r in random.sample(off[f], min(a.official, len(off[f]))):
            add(r, "worked official")
        seen = set()
        while len(seen) < a.harder:
            r = gen(HARD[f], 2600)
            if r["question"] not in seen and r["question"] not in held:
                seen.add(r["question"])
                add(r, "worked harder")
        st["worked, " + f] = min(a.official, len(off[f])) + len(seen)
    random.shuffle(out)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode())
    print(len(out), "examples", dict(st), "about", round(sum(len(r["question"]) + len(r["good"]["text"]) for r in out) / 3.2e6 + len(out) * 45e-6, 1), "M tokens")


if __name__ == "__main__":
    main()
