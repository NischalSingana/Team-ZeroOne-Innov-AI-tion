# Small Brain, Big Reasoning: Team ZeroOne

Innov-AI-tion 2027, Round 1. One **Qwen3-1.7B** with one LoRA adapter (1,755,440,128 parameters in total, limit 2.0 B)
for logic and aptitude puzzles, **including puzzle types it has never seen**.

**The idea in one line:** trust the fine-tuned model only when it agrees with itself, and otherwise ask the original.

Fine-tuning made the model better at puzzle types it was trained on and much worse at new ones, even with 60 training
families instead of 8. But when the tuned model is out of its depth, its samples stop agreeing. So `solve.py` uses one
model with two voices: LoRA adapter **on**, and, if those answers disagree, adapter **off**.

| Local test half, 300 puzzles not used for any choice | Seen | Harder | Unseen types | Objective |
|---|---|---|---|---|
| Qwen3-1.7B, zero-shot, one answer | 42% | 29% | 67% | 0.453 |
| Qwen3-1.7B, zero-shot, majority of 8 answers | 43% | 43% | 65% | 0.504 |
| Our adapter alone, one sample | 49% | 48% | 32% | 0.410 |
| **Submitted system** | 58% | 60% | 58% | 0.588 |

The two voting rows cost about the same: 2,870 generated tokens per puzzle for the zero-shot model, 2,793 for ours.

Demo video: link in the submission form · Report: [report/report.pdf](report/report.pdf) · Weights: [Hugging Face](https://huggingface.co/NischalSingana/zeroone-puzzle-qwen3-1.7b/tree/12e84f9b69d25d43a22fcdb46e4720ac3dad6e39)

## 1. Setup

Linux, one NVIDIA GPU with 16 GB or more, Python 3.12 to 3.14 (the organisers' image already has every package).

```bash
git clone https://github.com/NischalSingana/Team-ZeroOne-Innov-AI-tion.git
cd Team-ZeroOne-Innov-AI-tion
pip install -r requirements.txt
```

## 2. Get the weights

The base model files and our adapter are in one Hugging Face repository, pinned to one revision:

```bash
pip install -U huggingface_hub
hf download NischalSingana/zeroone-puzzle-qwen3-1.7b --revision 12e84f9b69d25d43a22fcdb46e4720ac3dad6e39 --local-dir weights
```

```
weights/                  Qwen3-1.7B, unmodified (config, tokenizer, 2 safetensors files)
weights/adapter/          our LoRA adapter (adapter_config.json, adapter_model.safetensors)
```

`solve.py` also accepts the starter-kit layout `weights/base` + `weights/adapter`. SHA-256 hashes are in
[logs/weights_sha256.txt](logs/weights_sha256.txt); check them with
`cd weights && shasum -a 256 -c ../logs/weights_sha256.txt`.

## 3. Run inference (offline)

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

This writes `predictions.csv`, `generations.jsonl` and `run_info.json`.

What `solve.py` does:

1. Hashes the weights, counts the parameters, and loads the base model once with our LoRA adapter beside it
   (1,720,574,976 + 34,865,152 = **1,755,440,128** parameters in total).
2. **Round 1, adapter on:** each puzzle gets 5 short solutions at temperature 0.6. If at least 4 of the 5 `ANSWER:`
   lines agree, the puzzle is finished.
3. **Round 2, adapter off:** otherwise the unmodified base model adds 8 solutions, and the most common `ANSWER:` among
   all 13 wins.

Every answer is copied from a model generation of at most 1,024 new tokens. The code never reads or parses the puzzle
text: there is no solver, router, retrieval or tool at inference. No new batch starts after 95 minutes, which leaves 25
minutes of the 120-minute limit. If vLLM cannot start, the script falls back to transformers.

## 4. Reproduce the training

```bash
# a. Data (CPU, about 2 minutes, deterministic). The output is also included in data/.
python -m datagen.build --seen 8000 --harder 11000 --novel 19000 --seed 7

# b. Base model
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir weights/base

# c. LoRA training: about 38 minutes on one free T4 (16 GB); stops at step 300, the checkpoint we submit
python train_sft.py --model weights/base --train data/train_mix.jsonl.gz --max-tokens 5000000 \
    --accum 4 --lr 2e-4 --rank 32 --alpha 32 --seed 0 --plan-steps 455 --stop-step 300 --out runs/main
cp -r runs/main/adapter weights/adapter

# d. Local score
python solve.py --input data/eval_local.jsonl --output-dir out/ --weights-dir weights/
python evaluate.py out/predictions.csv data/eval_local.jsonl --details
```

**On Kaggle:** import and run [`reproduce.ipynb`](reproduce.ipynb) with a T4 GPU and internet on. The run fits in one session of the free weekly quota. On a T4 x2 session, use
`torchrun --nproc_per_node 2 train_sft.py ...` with the same arguments. We trained on a free Colab T4, which is the
same GPU; see [Limitations](#7-limitations).

The submitted run's configuration, loss and learning-rate log, hardware, GPU hours and weight hashes are in
[`logs/`](logs/).

## 5. What is in the repository

| Path | Purpose |
|---|---|
| `solve.py` | Inference: adaptive self-consistency with one model |
| `train_sft.py` | LoRA trainer that fits a 16 GB T4 (length-bucketed token batches, loss on solution tokens only) |
| `reproduce.ipynb` | Steps a to d as a notebook for a free Kaggle or Colab T4 |
| `datagen/common.py` | Constraint engine: makes a puzzle, proves the answer unique, writes the deduction |
| `datagen/harder.py` | Harder versions of the 8 given families |
| `datagen/novel.py` | 62 new puzzle families (52 used for training, 10 held out) |
| `datagen/augment.py` | New names and wording for the provided puzzles |
| `datagen/build.py` | Builds the training mix and the local test, with leak checks |
| `data/train_mix.jsonl.gz` | All 38,000 training puzzles we generated or augmented |
| `data/eval_local.jsonl` | 600-puzzle local test: seen / harder / unseen (the 10 held-out families) |
| `data/eval_bbh.jsonl`, `make_ood.py` | 200 BIG-Bench-Hard puzzles, evaluation only |
| `report/` | Technical report (PDF and its HTML source) |
| `ablation_eval.py` | Scores several adapters and settings in one process |
| `evaluate.py`, `validate.py` | Organisers' scripts, unchanged |
| `results/` | Every score quoted here and in the report |
| `logs/` | Training config, loss log, hardware, GPU hours, weight hashes |

## 6. Datasets, models and tools used

| What | Licence | Use |
|---|---|---|
| Qwen/Qwen3-1.7B @ `70d244cc86cc` | Apache-2.0 | Base model |
| Organisers' starter kit (`train.jsonl`, `dev.jsonl`) | Competition | 8,000 augmented training puzzles; 200 dev puzzles in the local test |
| Our own generators (`datagen/`) | This repository | 30,000 training puzzles, 400 local test puzzles |
| BIG-Bench-Hard, 10 tasks | MIT | Evaluation only, never trained on |

No puzzle, solution or label was written by a language model: all generated data comes from the Python programs in
`datagen/`. The code in this repository, the report and the video were made with the help of an AI coding assistant
(Claude); it is not used at training or inference time.

## 7. Limitations

- Our local test is easier than the organisers' (zero-shot scores 0.44 on ours and 0.245 on theirs), so compare
  differences, not absolute numbers.
- Our run was planned for 455 steps, but it hit a CUDA out-of-memory error after step 350. We submit its step-300
  checkpoint. `train_sft.py` now sets an allocator option against memory fragmentation, and the command above
  stops at step 300 with the same learning-rate schedule. We have not repeated the full run.
- The submitted adapter was trained on a Colab T4. On Kaggle's T4 we ran the same `train_sft.py` for the two ablation
  arms (1.4 M tokens each), not the full command above.
- Each split of the final local test has about 100 puzzles, so a split accuracy is uncertain by roughly ±10 points.

Code licence: see [LICENSE](LICENSE). The base model stays under Apache-2.0.
