"""Recompute the tables of the report from stored attempts.

python results/table.py results/eval_sets/*.jsonl.gz [--families]

Every line of an attempts file holds: id, set, family, ok (1 = right and finished), p (normalised answer), n (tokens),
fin (finished?), lp (summed log-probability), text. Families count equally inside a set, as in evaluate.py.
"""
import collections
import gzip
import json
import math
import os
import sys

UNSEEN = ("held", "held2", "unseen")


def load(path):
    by = collections.OrderedDict()
    with gzip.open(path, "rt") as f:
        for l in f:
            x = json.loads(l)
            by.setdefault(x["id"], []).append(x)
    return by


def majority(X):
    """1 if the most common answer is right; ties go to the answer with the higher mean log-probability."""
    c, best = collections.Counter(), {}
    for x in X:
        if x["p"]:
            c[x["p"]] += 1
            best[x["p"]] = max(best.get(x["p"], -1e9), x.get("lp", 0.0) / max(1, x["n"]))
    if not c:
        return 0
    k = max(c, key=lambda k: (c[k], best[k]))
    return int(any(x["ok"] for x in X if x["p"] == k))


def scores(by, votes=0):
    """accuracy per set: mean of single attempts (votes = 0) or the majority of the first `votes` attempts"""
    fam = collections.defaultdict(lambda: collections.defaultdict(list))
    for X in by.values():
        s = "unseen" if X[0]["set"] in UNSEEN else X[0]["set"]
        fam[s][X[0]["family"]].append(majority(X[:votes]) if votes else sum(x["ok"] for x in X) / len(X))
    acc = {s: sum(sum(v) / len(v) for v in f.values()) / len(f) for s, f in fam.items()}
    if all(s in acc for s in ("seen", "harder", "unseen")):
        acc["objective"] = math.exp(.3 * math.log(max(acc["seen"], .01)) + .3 * math.log(max(acc["harder"], .01)) + .4 * math.log(max(acc["unseen"], .01)))
    return acc, fam


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    cols = ("seen", "harder", "unseen", "objective", "bbh")
    print(f"{'':28s}{'n':>3s}" + "".join(f"{c:>11s}" for c in cols) + "     tokens  unfinished")
    F = {}
    for p in files:
        by = load(p)
        n = min(map(len, by.values()))
        A = [x for X in by.values() for x in X]
        name = os.path.basename(p).replace(".jsonl.gz", "")
        one, F[name] = scores(by)
        show = lambda a: "".join(f"{a[c]:11.3f}" if c in a else " " * 11 for c in cols)
        print(f"{name:28s}{1:3d}{show(one)}{sum(x['n'] for x in A) / len(A):11.0f}{100 * sum(1 - x['fin'] for x in A) / len(A):11.1f}%")
        if n > 1:
            print(f"{'  majority':28s}{n:3d}{show(scores(by, n)[0])}")
    if "--families" in sys.argv:
        for s in sorted({s for f in F.values() for s in f}):
            for k in sorted({k for f in F.values() for k in f.get(s, {})}):
                print(f"{s:8s}{k:36s}" + "".join(f"{100 * sum(f[s][k]) / len(f[s][k]):6.0f}" if k in f.get(s, {}) else "     -" for f in F.values()))


if __name__ == "__main__":
    main()
