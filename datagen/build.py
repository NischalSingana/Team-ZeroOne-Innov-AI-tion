"""Build the training mixture and the local evaluation sets.

python -m datagen.build --kit data --out data --seen 8000 --harder 11000 --novel 19000 --seed 7
"""
import argparse
import collections
import gzip
import json
import os
import random

from evaluate import extract_answer, normalize_answer
from .augment import augment
from .harder import HARD
from .novel import NOVEL

# New puzzle types that are NEVER trained on: our honest estimate of transfer to unseen types.
HOLDOUT = {"stack_queue", "digit_scan", "sorting_machine", "points_table", "grid_moves", "snail", "odd_one_out", "number_steps", "common_day", "bells"}


def rd(p):
    return [json.loads(l) for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p)) if l.strip()]


def wr(p, rows):
    with (gzip.open(p, "wt") if p.endswith(".gz") else open(p, "w")) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ok(r, cap):
    a = normalize_answer(extract_answer(r["solution"]), r["answer_type"])
    return a and a == normalize_answer(r["answer"], r["answer_type"]) and len(r["solution"]) <= cap


def gen(gs, cap):
    while True:
        r = random.choice(gs)()
        if r and ok(r, cap):
            return r


def novel_pool(n, keep, seen, cap):
    """Balanced over families: a generator may emit several families, so accept with a per-family quota."""
    out, cnt, miss = [], collections.Counter(), 0
    while len(out) < n:
        r = random.choice(NOVEL)()
        if not r or not ok(r, cap) or not keep(r["family"]) or r["question"] in seen:
            continue
        lim = 1.15 * n / 55 + miss // 400
        if cnt[r["family"]] >= lim:
            miss += 1
            continue
        cnt[r["family"]] += 1
        seen.add(r["question"])
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default="data")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seen", type=int, default=7000)
    ap.add_argument("--harder", type=int, default=7000)
    ap.add_argument("--novel", type=int, default=14000)
    ap.add_argument("--max-chars", type=int, default=2600, help="longest solution kept (about 900 tokens)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kit = next(p for p in (f"{a.kit}/train.jsonl", f"{a.kit}/train.jsonl.gz") if os.path.exists(p))
    train, dev = rd(kit), rd(f"{a.kit}/dev.jsonl")

    # ---- evaluation (its own seed; its questions are excluded from training)
    random.seed(12345)
    by = collections.defaultdict(list)
    for r in dev:
        by[r["family"]].append(r)
    ev = [{**r, "split": "seen"} for f in sorted(by) for r in by[f][:25]]
    ev += [{**gen(HARD[f], a.max_chars), "split": "harder"} for f in HARD for _ in range(25)]
    c = collections.Counter()
    while sum(c.values()) < 20 * len(HOLDOUT):
        r = random.choice(NOVEL)()
        if r and r["family"] in HOLDOUT and c[r["family"]] < 20:
            c[r["family"]] += 1
            ev.append({**r, "split": "unseen"})
    for i, r in enumerate(ev):
        r["id"] = f"ev{i:05d}"
    wr(f"{a.out}/eval_local.jsonl", ev)
    seen = {r["question"] for r in ev} | {r["question"] for r in dev}

    # ---- training
    random.seed(a.seed)
    rows, fam = [], collections.defaultdict(list)
    for r in train:
        if ok(r, a.max_chars):
            fam[r["family"]].append(r)
    for f in sorted(fam):
        for r in random.sample(fam[f], a.seen // len(fam)):
            rows.append({**augment(r), "source": "seen"})
    for f in HARD:
        k = 0
        while k < a.harder // len(HARD):
            r = gen(HARD[f], a.max_chars)
            if r["question"] not in seen:
                seen.add(r["question"])
                rows.append({**r, "source": "harder"})
                k += 1
    rows += [{**r, "source": "novel"} for r in novel_pool(a.novel, lambda f: f not in HOLDOUT, seen, a.max_chars)]
    random.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"tr{i:06d}"
    assert not {r["question"] for r in rows} & {r["question"] for r in ev}
    assert not {r["family"] for r in rows} & HOLDOUT
    wr(f"{a.out}/train_mix.jsonl.gz", rows)
    st = {"n": len(rows), "by_source": collections.Counter(r["source"] for r in rows), "by_family": collections.Counter(f"{r['source']}/{r['family']}" for r in rows), "holdout": sorted(HOLDOUT),
          "eval": collections.Counter(f"{r['split']}/{r['family']}" for r in ev), "args": vars(a)}
    json.dump(st, open(f"{a.out}/mix_stats.json", "w"), indent=1)
    print(st["n"], dict(st["by_source"]), "families:", len({r["family"] for r in rows}), "chars", sum(len(r["question"]) + len(r["solution"]) for r in rows))


if __name__ == "__main__":
    main()
