"""Worked solutions for one more kind of puzzle: letter codes, the only given type that practice did not improve.

python make_worked.py --out data/worked_codes.jsonl.gz --official 1500 --harder 3000 --ban data/pool_h2.jsonl.gz ...

The model answers them quickly and often with a false letter step, so correct attempts are rare and practice has little to
reward. The solutions come from the organisers' training file (difficulty 2 and 3) and from our generator of harder codes.
Codes with numbers are left out: there, worked solutions made the model worse and practice alone works.
"""
import argparse
import gzip
import json
import random
import re

from datagen.build import gen
from datagen.harder import HARD
from make_pairs import rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--official", type=int, default=1500)
    ap.add_argument("--harder", type=int, default=3000)
    ap.add_argument("--ban", nargs="*", default=[], help="files whose puzzles must not appear")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    seen = {r["question"] for p in ["data/eval_sets.jsonl", "data/dev.jsonl", "data/final_test.jsonl"] + a.ban for r in rd(p)}
    out = []

    def add(r, source):
        if r["question"] not in seen:
            seen.add(r["question"])
            out.append(dict(id=f"wc{len(out)}", source=source, family="coding", question=r["question"], good=dict(text=r["solution"], lp=0.0, fin=1), bad=None))
    plain = [r for r in rd("data/train.jsonl.gz") if r["family"] == "coding" and int(r["difficulty"]) >= 2 and not re.search(r"\d", r["question"] + r["answer"])]
    for r in random.sample(plain, len(plain)):
        if len(out) < a.official:
            add(r, "worked official")
    n = len(out)
    while len(out) < n + a.harder:
        add(gen(HARD["coding"], 2600), "worked harder")
    random.shuffle(out)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode())
    print(n, "official and", len(out) - n, "harder letter codes with worked solutions, of", len(plain), "official ones that fit")


if __name__ == "__main__":
    main()
