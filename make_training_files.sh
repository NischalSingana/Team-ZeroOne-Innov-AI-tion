#!/bin/bash
# Rebuilds every training file of the submitted weights from the stored puzzles and attempts and compares it with data/.
#
#   bash make_training_files.sh [folder]        a laptop CPU is enough; most of the time goes into the worked letter codes
#
# The choice of solutions is seeded, so each file must come out the same. (check1 and check2 were made before the field
# "pair" existed; it is left out of the comparison.)
set -euo pipefail
cd "$(dirname "$0")"
OUT=${1:-rebuilt}; mkdir -p "$OUT"
FIRST="--pool data/pool_r5.jsonl.gz data/pool_rl.jsonl.gz --gen data/attempts_1.jsonl.gz"
SECOND="--pool data/pool_h2.jsonl.gz data/pool_h2_choice.jsonl.gz data/pool_h4.jsonl.gz --gen data/attempts_2_given.jsonl.gz data/attempts_2_other.jsonl.gz"

# Checker: pairs of a right and a wrong attempt, plus puzzles that were always or never solved
python3 make_check_data.py $FIRST --pairs 1 --extra 2500 --out "$OUT/check1.jsonl.gz"
python3 make_check_data.py $FIRST --pairs 2 --extra 4000 --seed 1 --out "$OUT/check2.jsonl.gz"
python3 make_check_data.py $SECOND --pairs 2 --extra 2000 --versus --seed 5 --out "$OUT/check3.jsonl.gz"

# Second solver: pairs of a right and a wrong attempt at the same puzzle
python3 make_pairs.py $SECOND --per-puzzle 2 --keep-solved 0 --max-tokens 900 --seed 3 --out "$OUT/part3_pairs.jsonl.gz"

# First solver: one right attempt per puzzle, and worked solutions of letter codes that it has not seen
python3 make_worked.py --official 1500 --harder 3000 --seed 11 --ban data/pool_h2.jsonl.gz data/pool_h2_choice.jsonl.gz data/pool_h4.jsonl.gz data/part1_right.jsonl.gz --out "$OUT/worked_codes.jsonl.gz"
python3 make_final_data.py $SECOND --per-puzzle 1 --per-easy 1 --tokens 14e6 --extra "$OUT/worked_codes.jsonl.gz" --seed 2 --out "$OUT/part2_right.jsonl.gz"

# Part 1: up to three right attempts per puzzle of the first practice, and 4,000 of the starter lesson's worked letter codes
python3 make_final_data.py $FIRST --per-puzzle 3 --per-easy 2 --tokens 12.2e6 --seed 2 --out "$OUT/own1.jsonl.gz"
python3 make_sft.py --pool data/pool_r1.jsonl.gz --gen "$OUT/none" --official 2500 --harder 2500 --seed 1 --out "$OUT/worked.jsonl.gz"
python3 - "$OUT" <<'PY'
import gzip, json, random, sys
out = sys.argv[1]
rd = lambda p: [json.loads(l) for l in (gzip.open(p, "rt") if p.endswith("gz") else open(p))]
test = {r["question"] for f in ("final_test", "eval_sets", "dev") for r in rd(f"data/{f}.jsonl")}
codes = [r for r in rd(f"{out}/worked.jsonl.gz") if r["family"] == "coding" and r["question"] not in test]
random.seed(2)
random.shuffle(codes)
part1 = rd(f"{out}/own1.jsonl.gz") + codes[:4000]
random.shuffle(part1)
with gzip.GzipFile(f"{out}/part1_right.jsonl.gz", "wb", mtime=0) as f:
    f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part1).encode())
plain = lambda R: [{k: v for k, v in r.items() if k != "pair"} for r in R]
for name in ("part1_right", "part2_right", "part3_pairs", "check1", "check2", "check3"):
    a, b = rd(f"{out}/{name}.jsonl.gz"), rd(f"data/{name}.jsonl.gz")
    print(f"{name:12} {len(a):7,} lines   {'the same as in data/' if plain(a) == plain(b) else 'DIFFERENT from data/'}")
PY
