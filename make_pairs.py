"""Turn checked attempts into training pairs.

python make_pairs.py --pool data/pool_r1.jsonl.gz --gen gen_0.jsonl.gz gen_1.jsonl.gz ... --out data/pairs_r1.jsonl.gz

Puzzles with right and wrong attempts give up to --per-puzzle pairs. A share of the puzzles that were always solved is
kept without a wrong attempt. For answers that are easy to guess (yes/no and similar) a puzzle is used only if the model
is usually right, so that lucky guesses with bad reasoning are not rewarded.
"""
import argparse
import collections
import glob
import gzip
import json
import random


def rd(p):
    """Reads .jsonl or .jsonl.gz; a file cut off by a stopped session is read up to the last complete line."""
    out = []
    try:
        with (gzip.open(p, "rt") if p.endswith("gz") else open(p)) as f:
            for l in f:
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:
                    break
    except (EOFError, OSError):
        pass
    return out


GUESS = {"yes", "no", "true", "false", "0", "1", "clockwise", "anticlockwise", "knight", "knave", "a", "b", "c", "d", "e"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-puzzle", type=int, default=2)
    ap.add_argument("--keep-solved", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=720, help="longest good attempt")
    ap.add_argument("--extra", nargs="*", default=[], help="files with worked solutions, used in full")
    ap.add_argument("--long-bad", type=float, default=0.25, help="chance to use an unfinished attempt as the wrong one when finished ones exist too")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    pool = {r["id"]: r for p in a.pool for r in rd(p)}
    by = collections.defaultdict(list)
    for g in a.gen:
        for p in sorted(glob.glob(g)):
            for x in rd(p):
                by[x["id"]].append(x)
    out, st = [], collections.Counter()
    fam = collections.defaultdict(lambda: [0, 0])
    for i in sorted(by):
        r, X = pool[i], by[i]
        fam[(r["source"], r["family"])][0] += sum(x["ok"] for x in X)
        fam[(r["source"], r["family"])][1] += len(X)
        st["puzzles"] += 1
        st["attempts"] += len(X)
        C = [x for x in X if x["ok"] and x["same"] and x["n"] <= a.max_tokens and x["text"].count("ANSWER:") == 1]
        W = [x for x in X if not x["ok"] and x["same"] and x["fin"]]
        L = [x for x in X if not x["fin"] and x["same"]]
        if L and (not W or random.random() < a.long_bad):
            W = W + L[:1]
        rate = sum(x["ok"] for x in X) / len(X)
        if rate == 0:
            st["never solved"] += 1
        if rate == 1:
            st["always solved"] += 1
        if not C or (str(r["answer"]).lower() in GUESS and rate < .6):
            continue
        q = dict(id=i, source=r["source"], family=r["family"], question=r["question"])
        s = lambda x: dict(text=x["text"], lp=x["lp"], fin=x["fin"])
        if W:
            random.shuffle(C)
            random.shuffle(W)
            for g, b in list(zip(C, W))[:a.per_puzzle]:
                out.append(dict(q, good=s(g), bad=s(b)))
                st["pairs"] += 1
        elif random.random() < a.keep_solved:
            out.append(dict(q, good=s(random.choice(C)), bad=None))
            st["kept solved"] += 1
    held = {r["question"] for p in ("data/eval_sets.jsonl", "data/dev.jsonl", "data/final_test.jsonl") for r in rd(p)}
    for p in a.extra:
        out += rd(p)
        st["worked"] = len(out) - st["pairs"] - st["kept solved"]
    assert not held & {r["question"] for r in out}
    random.shuffle(out)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode())
    print(dict(st), "lines", len(out))
    for s in ("official", "harder", "novel"):
        v = {k[1]: x for k, x in fam.items() if k[0] == s}
        if v:
            print(s, f"mean {sum(x[0] for x in v.values()) / sum(x[1] for x in v.values()):.3f}", {k: round(x[0] / x[1], 2) for k, x in sorted(v.items(), key=lambda z: z[1][0] / z[1][1])})


if __name__ == "__main__":
    main()
