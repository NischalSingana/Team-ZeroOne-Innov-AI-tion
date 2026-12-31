"""Training data for the checker: right and wrong attempts of our own model, labelled by the official normaliser.

python make_check_data.py --pool data/pool_*.jsonl.gz --gen harvest/*.jsonl.gz --out data/check_train.jsonl.gz --pairs 1 --extra 2500

Most examples come in pairs: a right and a wrong attempt at the same puzzle, so that the checker has to look at the
reasoning and cannot get by with knowing which puzzles are hard. --extra adds puzzles that were always solved and puzzles
that were never solved, one attempt each, so that its confidence stays realistic. With --versus, one pair per puzzle is
also shown side by side, in random order: is the answer of solution A right, or that of solution B? Unfinished attempts are
left out.
"""
import argparse
import collections
import glob
import gzip
import json
import random

from checker import set_aside


def rows(patterns):
    for p in patterns:
        for f in sorted(glob.glob(p, recursive=True)):
            for l in gzip.open(f, "rt"):
                yield json.loads(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=1, help="right + wrong pairs per puzzle")
    ap.add_argument("--extra", type=int, default=2500, help="always solved puzzles, and as many never solved ones")
    ap.add_argument("--versus", action="store_true", help="also show one right and one wrong solution of each puzzle side by side")
    ap.add_argument("--set-aside", type=float, default=0.0, help="use only this share of the puzzles, which the solver has not trained on")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    Q = {r["id"]: r for r in rows(a.pool)}
    by = collections.defaultdict(list)
    for x in rows(a.gen):
        if x["fin"] and x["p"] and (not a.set_aside or set_aside(x["id"], a.set_aside)):
            by[x["id"]].append(x)
    out, solved, never = [], [], []
    add = lambda i, x, pair=None: out.append(dict(id=i, family=Q[i]["family"], source=Q[i]["source"], question=Q[i]["question"], solution=x["text"], right=int(x["ok"]), pair=pair))
    for i in sorted(by):
        good, bad = [x for x in by[i] if x["ok"]], [x for x in by[i] if not x["ok"]]
        if good and bad:
            for k, (g, b) in enumerate(list(zip(rnd.sample(good, len(good)), rnd.sample(bad, len(bad))))[:a.pairs]):
                add(i, g, f"{i}/{k}")
                add(i, b, f"{i}/{k}")
            if a.versus:                         # another right and another wrong solution than in the first pair, where there are any
                g, b = good[-1], bad[-1]
                x, y = (g, b) if rnd.random() < .5 else (b, g)
                add(i, x)
                out[-1]["against"] = y["text"]
        elif len(by[i]) >= 3:
            (solved if good else never).append(i)
    n = len(out)
    for part in (solved, never):
        for i in rnd.sample(part, min(a.extra, len(part))):
            add(i, rnd.choice(by[i]))
    rnd.shuffle(out)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode())
    print(f"{len(out)} examples, {n} of them in pairs, {sum(r['right'] for r in out) / len(out):.2f} right,", collections.Counter(r["family"] for r in out).most_common(8))


if __name__ == "__main__":
    main()
