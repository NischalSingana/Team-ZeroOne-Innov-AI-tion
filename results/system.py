"""Recompute what each part of the system adds, from the stored outputs.

python results/system.py

1. The locked test: the submitted system, the same attempts without the checker, and our previous system.
2. The tuning run on 810 development puzzles: how independent the mistakes of the two solvers are.
3. The three checkers on the same stored attempts of an earlier solver.
4. The final checker, an adapter, placed without training on four versions of the model.
"""
import collections
import csv
import gzip
import json
import math
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import normalize_answer  # noqa: E402
from solve import extract_answer, key  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = f"{HERE}/final_test/solve_output"
TRUST = 3.0


def rows(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return [json.loads(line) for line in f]


def right(answer, r):
    a = normalize_answer(answer, r["answer_type"])
    return int(a != "" and a == normalize_answer(str(r["answer"]), r["answer_type"]))


def groups(labels, split):
    g = collections.defaultdict(list)
    for i, r in labels.items():
        g[split(r), r["family"]].append(i)
    return g


def objective(ok, g):
    """The official formula: families count equally inside a split; seen^0.3 x harder^0.3 x unseen^0.4."""
    acc = collections.defaultdict(list)
    for (s, _), ids in g.items():
        acc[s].append(st.mean(ok[i] for i in ids))
    a = {s: st.mean(v) for s, v in acc.items()}
    return a["seen"] ** .3 * a["harder"] ** .3 * a["unseen"] ** .4, a


def spread(better, worse, g, n=1000):
    """Mean gain and its standard error: puzzles are drawn again, family by family, the same ones for both systems."""
    rnd, d = random.Random(0), []
    for _ in range(n):
        s = {k: rnd.choices(v, k=len(v)) for k, v in g.items()}
        d.append(objective(better, s)[0] - objective(worse, s)[0])
    return f"{st.mean(d):+.3f} +- {st.pstdev(d):.3f}"


def attempts(path, labels, later=None):
    """puzzle -> [(solver, normalised answer key, right?, tokens, log-odds of the checker or None)]"""
    text, odds = collections.defaultdict(list), collections.defaultdict(dict)
    for x in rows(path) + (rows(later) if later else []):
        if x["id"] in labels:
            if isinstance(x["sample"], int):
                text[x["id"]].append(x)
            elif x["sample"].startswith("check"):      # "versus" lines: side-by-side comparisons, which did not help
                odds[x["id"]][int(x["sample"].split()[1])] = x["log_odds"]
    return {i: [(x.get("solver", 1), key(extract_answer(x["text"])), right(extract_answer(x["text"]), labels[i]), x["n_tokens"], odds[i].get(j)) for j, x in enumerate(text[i])] for i in labels}


def vote(X, checked):
    c, ok = collections.defaultdict(float), {}
    for _, k, r, _, o in X:
        if k and (not checked or o is not None):
            c[k] += math.exp(min(o, TRUST)) if checked else 1
            ok.setdefault(k, r)
    return ok[max(c, key=c.get)] if c else 0


def locked_test():
    lab = {r["id"]: r for r in rows(f"{HERE}/../data/final_test.jsonl")}
    g, A = groups(lab, lambda r: r["split"]), attempts(f"{FULL}/generations.jsonl.gz", lab)
    first = {i: [x for x in X if x[0] == 1][:2] + [x for x in X if x[0] == 2][:1] for i, X in A.items()}
    answers = lambda p: {r["id"]: right(r["answer"], lab[r["id"]]) for r in csv.DictReader(open(p)) if r["id"] in lab}
    prev = f"{HERE}/final_test/previous"
    S = {"first solver, one answer": {i: st.mean(x[2] for x in X if x[0] == 1) for i, X in first.items()},
         "second solver, one answer": {i: st.mean([x[2] for x in X if x[0] == 2]) for i, X in first.items()},
         "both solvers, 3 answers, plain vote": {i: vote(X, False) for i, X in first.items()},
         "both solvers, 3 answers, checked": {i: vote(X, True) for i, X in first.items()},
         "all answers, plain vote": {i: vote(X, False) for i, X in A.items()},
         "all answers, checked = solve.py": answers(f"{FULL}/predictions.csv"),
         "a right answer was among them": {i: max(x[2] for x in X) for i, X in A.items()},
         "previous system, same GPU": answers(f"{prev}/solve_output_t4/predictions.csv"),
         "previous system, H100": answers(f"{prev}/solve_output/predictions.csv")}
    print(f"1. LOCKED TEST, {len(lab):,} puzzles, one Tesla T4\n{'':38}{'seen':>8}{'harder':>8}{'unseen':>8}{'objective':>11}")
    for n, ok in S.items():
        o, a = objective(ok, g)
        print(f"{n:38}{a['seen']:8.3f}{a['harder']:8.3f}{a['unseen']:8.3f}{o:11.3f}")
    new = S["all answers, checked = solve.py"]
    for n in ("all answers, plain vote", "previous system, same GPU", "previous system, H100"):
        print(f"gain over '{n}': {spread(new, S[n], g)}, {sum(new[i] > S[n][i] for i in lab)} puzzles won, {sum(new[i] < S[n][i] for i in lab)} lost")
    J = [(o > 0) == bool(r) for X in A.values() for _, _, r, _, o in X if o is not None]
    print(f"the checker judged {st.mean(J):.1%} of {len(J):,} solutions correctly")


def two_solvers():
    lab = {r["id"]: r for r in rows(f"{HERE}/../data/eval_sets.jsonl") if r["set"] != "bbh"}
    g = groups(lab, lambda r: "unseen" if r["set"].startswith("held") else r["set"])
    A = attempts(f"{HERE}/tuning_run/generations.jsonl.gz", lab)
    print(f"\n2. TUNING RUN, {len(A)} development puzzles: 2 + 2 answers at temperature 0.6, then 2 + 2 at 0.9")
    rnd, res = random.Random(0), {}
    for name, a, b in (("first solver twice", 1, 1), ("second solver twice", 2, 2), ("one of each", 1, 2)):
        for t, part in (("0.6", slice(0, 2)), ("0.9", slice(2, 4))):
            x, y, same_wrong = [], [], []
            for X in A.values():
                P, Q = ([z for z in X if z[0] == s][part] for s in (a, b))
                for p, q in ([(P[0], P[1])] if a == b else [(p, q) for p in P for q in Q]) if len(P) == len(Q) == 2 else []:
                    x += [p[2], q[2]]
                    y += [q[2], p[2]]
                    same_wrong.append(p[1] == q[1] and p[1] != "" and not p[2])
            print(f"{name:22} temperature {t}: right/wrong correlation {st.correlation(x, y):.2f}, same wrong answer twice {st.mean(same_wrong):.1%}")
    pick = lambda sets: {i: st.mean(vote([X[j] for j in s], False) for s in sets) for i, X in A.items()}
    one, both = pick([(0, 1, 4, 5)]), pick([(a, b, c, d) for a in (0, 1) for b in (2, 3) for c in (4, 5) for d in (6, 7)])
    print(f"plain vote of 4 answers: first solver {objective(one, g)[0]:.3f}, two of each solver {objective(both, g)[0]:.3f}, gain {spread(both, one, g)}")
    # the run stopped at its time limit before the checker had read every solution; judged_later holds the rest
    A = attempts(f"{HERE}/tuning_run/generations.jsonl.gz", lab, f"{HERE}/tuning_run/judged_later.jsonl.gz")
    print(f"{'answers per puzzle':20}" + "".join(f"{k:7}" for k in range(1, 9)))
    for name, checked in (("plain vote", False), ("checked votes", True)):
        line = []
        for k in range(1, 9):
            rnd, ok = random.Random(k), collections.defaultdict(float)
            for i, X in A.items():
                for r in range(20):              # k answers drawn at random, half from each solver
                    h = (k + r % 2) // 2
                    ok[i] += vote(rnd.sample([x for x in X if x[0] == 1], h) + rnd.sample([x for x in X if x[0] == 2], k - h), checked) / 20
            line.append(objective(ok, g)[0])
        print(f"{name:20}" + "".join(f"{x:7.3f}" for x in line))
    p, c = ({i: vote(X, checked) for i, X in A.items()} for checked in (False, True))
    print(f"all 8 answers: gain of the checked votes {spread(c, p, g)}")


def checkers():
    lab = {r["id"]: r for r in rows(f"{HERE}/../data/eval_sets.jsonl") if r["set"] != "bbh"}
    g = groups(lab, lambda r: "unseen" if r["set"].startswith("held") else r["set"])
    T = collections.defaultdict(list)
    for x in rows(f"{HERE}/eval_sets/final_b.jsonl.gz"):
        if x["id"] in lab:
            T[x["id"]].append(x)
    print("\n3. THREE CHECKERS on the same 8 answers of the previous solver to each of 810 development puzzles")
    plain = {i: vote([(1, x["p"], x["ok"], 0, None) for x in X], False) for i, X in T.items()}
    print(f"{'plain vote':12} objective {objective(plain, g)[0]:.3f}")
    for n in ("check1", "check2", "check3"):
        d = {(x["id"], x["k"]): x["d"] for x in rows(f"{HERE}/checker/{n}_on_final_b.jsonl.gz")}
        c = {i: vote([(1, x["p"], x["ok"], 0, d.get((i, k))) for k, x in enumerate(X)], True) for i, X in T.items()}
        J = [(d[i, k] > 0) == bool(x["ok"]) for i, X in T.items() for k, x in enumerate(X) if (i, k) in d]
        print(f"{n:12} objective {objective(c, g)[0]:.3f}, gain {spread(c, plain, g)}, judged {st.mean(J):.1%} of {len(J):,} solutions correctly")


def foundations():
    print("\n4. THE SAME CHECKER ON FOUR VERSIONS OF THE MODEL: the same solutions, the adapter is not trained again")
    for name, where in (("base", "the original Qwen3-1.7B"), ("final_b", "our previous solver"), ("part1", "part 1, where it was trained"), ("part2", "the first solver")):
        X = rows(f"{HERE}/checker/check3_placed_on_{name}.jsonl")
        by = collections.defaultdict(lambda: ([], []))
        for x in X:
            by[x["id"]][0 if x["ok"] else 1].append(x["d"])
        order = [(a > b) + .5 * (a == b) for good, bad in by.values() for a in good for b in bad]
        print(f"{where:32} judged {st.mean((x['d'] > 0) == bool(x['ok']) for x in X):.1%} of {len(X):,} solutions correctly, put a right one above a wrong one of the same puzzle in {st.mean(order):.1%} of {len(order)} pairs")


if __name__ == "__main__":
    locked_test()
    two_solvers()
    checkers()
    foundations()
