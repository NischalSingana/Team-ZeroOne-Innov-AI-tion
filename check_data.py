"""Shows that no puzzle of the locked test and no held-out puzzle family got into the training data.

python check_data.py        (15 seconds; stops with an error if one is found)

Spacing, case and punctuation do not matter in the comparison. Repeats of development puzzles are listed as well: there is
one, the number series 7, 15, 31, 63, 127, 255.
"""
import collections
import glob
import gzip
import json
import re

from datagen.build import HOLDOUT
from datagen.pool import HOLDOUT2

DEVELOPMENT = ("eval_sets", "eval_bbh", "eval_local", "dev", "dev_unlabeled")
OTHER = ("train.", "train_mix.", "attempts")             # the starter kit, our first submission's mix, solutions without the puzzle text


def rows(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            yield json.loads(line)


def same(question):
    return re.sub(r"\W+", " ", question).lower().strip()


def main():
    locked = {same(r["question"]) for r in rows("data/final_test.jsonl")}
    dev = {same(r["question"]) for name in DEVELOPMENT for r in rows(f"data/{name}.jsonl")} - locked
    held_out = HOLDOUT | HOLDOUT2
    print(f"{len(locked):,} puzzles in the locked test, {len(dev):,} for development, {len(held_out)} held-out families\n")
    print(f"{'file':16}{'lines':>8}{'puzzles':>9}{'families':>10}{'in the locked test':>20}{'held-out':>10}{'in development':>16}")
    bad = 0
    for path in sorted(glob.glob("data/*.jsonl.gz")):
        name = path.split("/")[1]
        if name.startswith(OTHER):
            continue
        n, seen, families = 0, set(), collections.Counter()
        for r in rows(path):
            n += 1
            seen.add(same(r["question"]))
            families[r["family"]] += 1
        in_test, held = len(seen & locked), sum(families[f] for f in held_out)
        bad += in_test + held
        print(f"{name[:-9]:16}{n:8,}{len(seen):9,}{len(families):10}{in_test:20}{held:10}{len(seen & dev):16}")
    assert not bad, "a test puzzle or a held-out family is in the training data"
    print("\nclean")


if __name__ == "__main__":
    main()
