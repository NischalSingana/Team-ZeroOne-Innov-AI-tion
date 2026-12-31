"""Final training set: checked solutions written by the practised model (same size, same base), for free Kaggle GPUs.

python make_final_data.py --pool data/pool_*.jsonl.gz --gen harvest/*.jsonl.gz --out data/final_train.jsonl.gz --tokens 23000000

Only attempts with the right answer are used. Puzzles the model solves every time give --per-easy solutions, harder ones up
to --per-puzzle, so that most of the training time goes to puzzles that are not yet easy.
"""
import argparse
import collections
import glob
import gzip
import json
import random

from checker import set_aside
from make_pairs import GUESS, rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-puzzle", type=int, default=2, help="solutions of a puzzle that was sometimes missed")
    ap.add_argument("--per-easy", type=int, default=1, help="solutions of a puzzle that was always solved")
    ap.add_argument("--max-tokens", type=int, default=900)
    ap.add_argument("--tokens", type=float, default=23e6, help="approximate size of the set in tokens, prompts included")
    ap.add_argument("--set-aside", type=float, default=0.0, help="share of the puzzles that is left for the checker")
    ap.add_argument("--extra", nargs="*", default=[], help="files with worked solutions, used in full")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    files = lambda ps: [f for p in ps for f in sorted(glob.glob(p))]
    pool = {r["id"]: r for p in files(a.pool) for r in rd(p)}
    held = {r["question"] for r in rd("data/eval_sets.jsonl")} | {r["question"] for r in rd("data/dev.jsonl")}
    by = collections.defaultdict(list)
    for p in files(a.gen):
        for x in rd(p):
            by[x["id"]].append(x)
    out, st = [], collections.Counter()
    for i in sorted(by):
        r, X = pool[i], by[i]
        assert r["question"] not in held
        if set_aside(i, a.set_aside):
            st["set aside"] += 1
            continue
        st["puzzles"], st["attempts"], st["right"] = st["puzzles"] + 1, st["attempts"] + len(X), st["right"] + sum(x["ok"] for x in X)
        C = [x for x in X if x["ok"] and x["fin"] and x["same"] and x["n"] <= a.max_tokens and x["text"].count("ANSWER:") == 1]
        rate = sum(x["ok"] for x in X) / len(X)
        if not C or (str(r["answer"]).lower() in GUESS and rate < .6):
            continue
        for k, x in enumerate(random.sample(C, min(len(C), a.per_easy if rate == 1 else a.per_puzzle))):
            out.append((k, dict(id=i, source=r["source"], family=r["family"], question=r["question"], good=dict(text=x["text"], lp=x["lp"], fin=1), bad=None), x["n"] + len(r["question"]) / 3.6 + 50))
    random.shuffle(out)
    out.sort(key=lambda z: z[0])                     # first one solution for every puzzle, then second ones
    keep, tot = [], 0.0
    for _, r, n in out:
        if tot + n > a.tokens:
            break
        keep.append(r)
        tot += n
    extra = [r for p in files(a.extra) for r in rd(p)]
    assert not held & {r["question"] for r in extra}
    keep += extra
    tot += sum((len(r["question"]) + len(r["good"]["text"])) / 3 + 50 for r in extra)
    random.shuffle(keep)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep).encode())
    print(dict(st), "->", len(keep), "solutions of", len(out), "possible, about", round(tot / 1e6, 1), "M tokens", collections.Counter(r["source"] for r in keep))


if __name__ == "__main__":
    main()
