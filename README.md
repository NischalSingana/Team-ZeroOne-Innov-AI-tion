# Small Brain, Big Reasoning: Team ZeroOne

Innov-AI-tion 2027, Round 1. One **Qwen3-1.7B** (1,720,574,976 parameters, limit 2.0 B) that solves logic and aptitude
puzzles, **including puzzle types it has never seen**.

**The idea in one line:** show worked solutions only where the model cannot start on its own; everywhere else, let it
practise on puzzles with an answer key and learn from its own correct attempts.

| Locked test, 1,280 puzzles | Seen types | Harder | Unseen types | Objective | Tokens per puzzle |
|---|---|---|---|---|---|
| Qwen3-1.7B, one answer | 36.5% | 29.2% | 57.8% | 0.410 | 372 |
| Qwen3-1.7B, majority of 8 answers | 44.2% | 39.2% | 66.7% | 0.503 | 2,979 |
| Our model, one answer | 62.3% | 64.8% | 71.5% | 0.666 | 337 |
| **Our model, `solve.py` (the submission)** | **69.0%** | **73.5%** | **78.5%** | **0.741** | **3,742** |

The test is `data/final_test.jsonl`: 1,280 puzzles that no training, tuning or model choice ever used. "Unseen" means
24 puzzle families that never occur in any training data. "Objective" is the official formula,
seen^0.3 × harder^0.3 × unseen^0.4.

[Report (PDF)](report/report.pdf) · [Weights](https://huggingface.co/NischalSingana/zeroone-puzzle-qwen3-1.7b/tree/2383f8926a8b9199b012797886de2714fbf60c13) · Demo video: link in the submission form

## 1. Setup

Linux, one NVIDIA GPU with 16 GB or more, Python 3.12 to 3.14 (the organisers' image already has every package).

```bash
git clone https://github.com/NischalSingana/Team-ZeroOne-Innov-AI-tion.git
cd Team-ZeroOne-Innov-AI-tion
pip install -r requirements.txt
hf download NischalSingana/zeroone-puzzle-qwen3-1.7b --revision 2383f8926a8b9199b012797886de2714fbf60c13 --local-dir weights
```

`weights/` is then a normal Hugging Face model folder: one set of merged weights, no adapter. The SHA-256 hashes are in
[logs/weights_sha256.txt](logs/weights_sha256.txt); check them with `cd weights && sha256sum -c ../logs/weights_sha256.txt`.

## 2. Run inference (offline)

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

This writes `predictions.csv`, `generations.jsonl` and `run_info.json`. To watch the model solve a single puzzle:

```bash
python ask.py --weights-dir weights "A snail climbs a 36 m wall. Each day it climbs 6 m and each night it slips back 4 m. On which day does it first reach the top?"
```

What `solve.py` does:

1. Hashes the weights, counts the parameters, and loads the model once.
2. **Round 1:** every puzzle gets 5 solutions at temperature 0.6. If the most common `ANSWER:` is at least
   4 votes ahead of the second one, the puzzle is finished.
3. **Later rounds:** the undecided puzzles get up to 15 more solutions, and stop as soon as one answer has that lead.
4. The most common `ANSWER:` wins. A tie goes to the answer the model gave with higher probability.

Every answer is copied from a model generation of at most 1,024 new tokens. The code never reads or parses the puzzle
text: there is no solver, router, retrieval or tool. No new batch starts after 90 minutes, which leaves 30 minutes of the
120-minute limit. On a slow GPU the script lowers the number of votes instead, so that every puzzle gets an answer; for
scale, a Tesla T4 needs 8.4 minutes for the first five answers to 200 puzzles.
If vLLM cannot start, the script falls back to transformers.

## 3. Reproduce the submitted weights (one free Kaggle session)

Open [`reproduce.ipynb`](reproduce.ipynb) on Kaggle, choose **GPU T4 x2**, turn the internet on, and run all cells. Or, in a
terminal on the same machine:

```bash
pip uninstall -y torchao          # Kaggle's old torchao breaks PEFT
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir weights/base
torchrun --nproc_per_node 2 train_po.py --model weights/base --data data/final_train_b.jsonl.gz --out runs/final_b \
    --lr 2e-4 --warmup 30 --seed 1
python merge_lora.py --base weights/base --adapter runs/final_b/adapter --out weights
```

Training takes about 1.5 hours (2.9 GPU hours). It starts from the original Qwen3-1.7B and uses only
`data/final_train_b.jsonl.gz`, which is in this repository. The configuration, loss and learning-rate log, hardware, GPU
hours and weight hashes of our run are in [`logs/final_b/`](logs/final_b/). GPU training is not bit-exact, so a new run gives
slightly different weights: a second run on another draw of the data (`final_train_a`) scored 0.649 on the development
puzzles, against 0.657 for the submitted one.

## 4. How the training data was made

The training file holds 32,847 solutions: 20,347 were written by our practised model, a copy of the same Qwen3-1.7B, and
12,500 are worked solutions for the five given families that the original model cannot start on its own. A model-written
solution was kept only if the official `normalize_answer` found the right answer. These are the steps that led there:

| Step | Command | Hardware | Log |
|---|---|---|---|
| 1. Make puzzles with one provable answer: 114 families for training, 24 held out | `python -m datagen.pool`, `python -m datagen.rl_pool` | laptop CPU | |
| 2. Let the original model try 8,312 of them, four times each | `python sample.py ... base=none` | free Kaggle T4s | |
| 3. Starter data: its own correct attempts, plus worked solutions for the five known families it cannot do alone | `python make_sft.py ...` | laptop CPU | [stage1](logs/stage1) |
| 4. Practice: reinforcement learning, reward 1 for a right `ANSWER:` line and 0 otherwise | `python train_rl.py ...` | one H100 (Modal, free credits) | [practice](logs/practice) |
| 5. Collect the practised model's correct solutions | `python sample.py ...`, `python make_final_data.py ...` | the same H100 | |
| 6. Train the submitted weights from the original model | section 3 | free Kaggle T4 x2 | [final_b](logs/final_b) |

The full commands are at the top of each script. All puzzles (`data/pool_*.jsonl.gz`), the starter data
(`data/stage1.jsonl.gz`) and the final data (`data/final_train_b.jsonl.gz`) are included, so section 3 does not depend on
the H100.

## 5. What is in the repository

| Path | Purpose |
|---|---|
| `solve.py` | Inference: voting in rounds with one model |
| `ask.py` | Watch the model solve one puzzle |
| `train_po.py` | LoRA trainer for one or two free T4s; made the submitted weights |
| `merge_lora.py` | Merges an adapter into the base weights |
| `soup.py`, `combine_lora.py` | Average two adapters (tested, no gain, not used) |
| `surprise.py` | Measures how surprising a training text is to the original model |
| `reproduce.ipynb` | Section 3 as a notebook for a free Kaggle T4 x2 session |
| `train_rl.py` | Practice: GRPO with the TRL library |
| `sample.py`, `make_sft.py`, `make_final_data.py`, `make_pairs.py` | Collect checked attempts and turn them into training data |
| `datagen/` | Puzzle generators: harder versions of the 8 given families and 130 new families, with leak checks |
| `data/` | All generated puzzles and training data, evaluation sets, and the final test |
| `results/` | Raw outputs behind every number quoted here and in the report; `python results/table.py results/eval_sets/*.gz` prints the tables |
| `logs/` | Configuration, loss and reward logs, hardware, GPU hours, weight hashes |
| `report/` | Technical report (PDF and its HTML source) |
| `evaluate.py`, `validate.py` | Organisers' scripts, unchanged |

## 6. Datasets, models and tools

| What | Licence | Use |
|---|---|---|
| Qwen/Qwen3-1.7B @ `70d244cc86cc` | Apache-2.0 | Base model; also wrote every model-written solution in the training data |
| Organisers' starter kit (`train.jsonl.gz`, `dev.jsonl`) | Competition | Seen-type training puzzles and worked solutions; seen-type test puzzles |
| Our own generators (`datagen/`) | This repository | All other puzzles |
| BIG-Bench-Hard, 10 tasks | MIT | Evaluation only, never trained on |
| TRL 1.21, PEFT, transformers, vLLM, PyTorch | Apache-2.0, BSD | Open-source libraries |

No other language model wrote training data. The code in this repository, the report and the video were made with the
help of an AI coding assistant (Claude); it is not used at training or inference time.

## 7. Limits

- Coding, scheduling and seating puzzles cause almost half of the wrong answers. The model states one false "must be" and
  does not check its final order against the clues.
- Our 24 unseen families were written by us and may be easier than the organisers' hidden ones. On BIG-Bench-Hard, a public
  benchmark, the gain is smaller (39% to 50%, one answer).
- The practice step used a rented H100. Its code, log and output data are included, and the submitted weights can be retrained
  on free Kaggle GPUs without it.

Code licence: see [LICENSE](LICENSE). The base model stays under Apache-2.0.
