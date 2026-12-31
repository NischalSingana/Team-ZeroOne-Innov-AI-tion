#!/bin/bash
# Trains the submitted weights from the original Qwen3-1.7B on two free T4 GPUs (Kaggle, accelerator "GPU T4 x2").
#
#   bash reproduce.sh solvers    both solvers         about 4 hours
#   bash reproduce.sh checker    the checker          about 7.5 hours
#   bash reproduce.sh all        everything           about 10.5 hours (a Kaggle session ends after 12)
#
# Every step writes its configuration, loss log, hardware and hashes to runs/<step>/logs. Our own logs are in logs/<step>.
# A step that is already finished is skipped, so the script can be started again after a stop.
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-all}; BASE=${BASE:-/tmp/base}; TMP=${TMP_MODELS:-/tmp}; GPUS=${GPUS:-2}

train() {   # train <name> <script> <arguments>
    [ -f "runs/$1/logs/run_summary.json" ] && { echo "$1 is already there"; return; }
    echo "== $1"; torchrun --nproc_per_node "$GPUS" "$2" --out "runs/$1" "${@:3}"
}
merged() {  # merged <step>: a full model with that adapter merged in
    [ -f "$TMP/with_$1/config.json" ] || python merge_lora.py --base "$BASE" --adapter "runs/$1/adapter" --out "$TMP/with_$1"
}

[ -f "$BASE/config.json" ] || python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e', local_dir='$BASE')"

# Part 1 of the solvers: correct solutions of the model after its first practice, and worked solutions for letter codes.   1.3 h
train part1 train_po.py --model "$BASE" --data data/part1_right.jsonl.gz --lr 2e-4 --warmup 30 --seed 1

if [ "$WHAT" != checker ]; then
    # First solver: part 1, then correct solutions of the model after its second practice.                                  1.1 h
    train part2 train_po.py --model "$BASE" --init-adapter runs/part1/adapter --data data/part2_right.jsonl.gz --lr 1.5e-4 --warmup 20 --seed 2
    # Second solver: the first one, trained further on pairs of a right and a wrong solution to the same puzzle.            1.6 h
    train part3 train_po.py --model "$BASE" --init-adapter runs/part2/adapter --data data/part3_pairs.jsonl.gz --lr 1e-4 --warmup 20 --max-len 1400 --seed 3
    python merge_lora.py --base "$BASE" --adapter runs/part2/adapter --out weights
    python combine_lora.py --out weights/second runs/part3/adapter:1 runs/part2/adapter:-1      # worn on top of the first solver
fi

if [ "$WHAT" != solvers ]; then
    # The checker learns in three steps. In the first two it sits on our previous solver (final_b), in the last on part 1.
    train final_b train_po.py --model "$BASE" --data data/final_train_b.jsonl.gz --lr 2e-4 --warmup 30 --seed 1          # 1.5 h
    merged final_b
    train check1 train_check.py --model "$TMP/with_final_b" --data data/check1.jsonl.gz                                  # 0.9 h
    train check2 train_check.py --model "$TMP/with_final_b" --init-adapter runs/check1/adapter --data data/check2.jsonl.gz --lr 8e-5 --batch-tokens 2700 --seed 3    # 1.3 h
    merged part1
    train check3 train_check.py --model "$TMP/with_part1" --init-adapter runs/check2/adapter --data data/check3.jsonl.gz --compare 1 --max-len 2048 --warmup 30 --seed 3    # 2.7 h
    mkdir -p weights/checker && cp runs/check3/adapter/adapter_config.json runs/check3/adapter/adapter_model.safetensors weights/checker/
fi
find weights -name "*.safetensors" -exec sha256sum {} +
