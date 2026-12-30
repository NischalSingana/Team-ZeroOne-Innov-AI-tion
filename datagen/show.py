"""Print a few freshly generated puzzles with their computed answers.

python -m datagen.show            three random families
python -m datagen.show dice snail list_ops
"""
import random
import sys

from .harder import HARD
from .more import MORE
from .novel import NOVEL
from .pool import valid


def main():
    want, shown = sys.argv[1:], set()
    gens = NOVEL + MORE + [g for v in HARD.values() for g in v]
    while len(shown) < (len(want) or 3):
        r = random.choice(gens)()
        if not valid(r) or r["family"] in shown or (want and r["family"] not in want):
            continue
        shown.add(r["family"])
        print(f"\033[1;36m{r['family']}\033[0m\n{r['question']}\n\033[1;32mcomputed answer: {r['answer']}\033[0m\n", flush=True)


if __name__ == "__main__":
    main()
