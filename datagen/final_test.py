"""The final test: 1,280 puzzles that no training, tuning or model choice ever used.

python -m datagen.final_test --out data/final_test.jsonl

seen: 400 official dev puzzles that are not in our evaluation sets; harder: 400 new ones from our generators;
unseen: 480 new puzzles from the 24 families that were never trained on.
"""
import argparse
import collections
import glob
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
    ap.add_argument("--out", default="data/final_test.jsonl")
    ap.add_argument("--exclude", nargs="*", default=[], help="more files whose questions must not appear")
    a = ap.parse_args()
    random.seed(90210)
    used = {r["question"] for r in rd(f"{a.data}/eval_sets.jsonl")}
    for p in glob.glob(f"{a.data}/pool_*.jsonl.gz") + [f"{a.data}/train.jsonl.gz", f"{a.data}/train_mix.jsonl.gz", f"{a.data}/stage1.jsonl.gz"] + a.exclude:
        used |= {r["question"] for r in rd(p)}           # short puzzles can come out twice by chance
    out = []
    dev = collections.defaultdict(list)
    for r in rd(f"{a.data}/dev.jsonl"):
        if r["question"] not in used:
            dev[r["family"]].append(r)
    for f in sorted(dev):
        out += [dict(r, split="seen") for r in random.sample(dev[f], 50)]
    for f in HARD:
        n = 0
        while n < 50:
            r = random.choice(HARD[f])()
            if r and ok(r, 4000) and r["question"] not in used:
                used.add(r["question"])
                out.append(dict(r, split="harder"))
                n += 1
    cnt = collections.Counter()
    while min(cnt[f] for f in HOLDOUT | HOLDOUT2) < 20:
        r = random.choice(NOVEL + MORE)()
        if r and r["family"] in HOLDOUT | HOLDOUT2 and cnt[r["family"]] < 20 and valid(r) and r["question"] not in used:
            used.add(r["question"])
            cnt[r["family"]] += 1
            out.append(dict(r, split="unseen"))
    random.shuffle(out)
    with open(a.out, "w") as f:
        for i, r in enumerate(out):
            f.write(json.dumps(dict(id=f"ft{i:04d}", split=r["split"], **{k: r[k] for k in KEYS[1:]}), ensure_ascii=False) + "\n")
    print(len(out), collections.Counter(r["split"] for r in out), len({r["family"] for r in out if r["split"] == "unseen"}), "unseen families")


if __name__ == "__main__":
    main()
