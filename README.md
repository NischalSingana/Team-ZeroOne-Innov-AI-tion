# Small Brain, Big Reasoning: Team ZeroOne

Innov-AI-tion 2027, Round 1. One **Qwen3-1.7B** in three roles (1,825,170,432 parameters in total, limit 2.0 B) that solves
logic and aptitude puzzles, **including puzzle types it has never seen**.

**The idea in one line:** a small model often writes the right solution and still gives the wrong answer, so we teach the
same model to judge its own solutions, and count its votes by how sure the judge is.

| Locked test, 1,280 puzzles | Seen types | Harder | Unseen types | Objective | Tokens per puzzle |
|---|---|---|---|---|---|
| Qwen3-1.7B, one answer | 36.5% | 29.2% | 57.8% | 0.410 | 372 |
| Qwen3-1.7B, majority of 8 answers | 44.2% | 39.2% | 66.7% | 0.503 | 2,979 |
| Our solver, one answer | 72.5% | 72.9% | 72.5% | 0.726 | 408 |
| Our solvers, 3 answers, plain majority | 76.0% | 74.2% | 79.2% | 0.767 | 1,273 |
| **Our system, `solve.py` (the submission)** | **80.0%** | **80.0%** | **81.2%** | **0.805** | **1,728** |

The test is `data/final_test.jsonl`: 1,280 puzzles that no training, tuning or model choice ever used. "Unseen" means
24 puzzle families that never occur in any training data. "Objective" is the official formula,
seen^0.3 × harder^0.3 × unseen^0.4. The run used one free Tesla T4 and took 108 minutes for 2,000 puzzles.

[Report (PDF)](report/report.pdf) · [Weights](https://huggingface.co/NischalSingana/zeroone-puzzle-qwen3-1.7b/tree/0e9ffaa2609dfd354ec8e407b21820c41d312948) · Demo video: link in the submission form

## 1. Setup

Linux, one NVIDIA GPU with 16 GB or more, Python 3.12 to 3.14 (the organisers' image already has every package).

```bash
git clone https://github.com/NischalSingana/Team-ZeroOne-Innov-AI-tion.git
cd Team-ZeroOne-Innov-AI-tion
pip install -r requirements.txt
hf download NischalSingana/zeroone-puzzle-qwen3-1.7b --revision 0e9ffaa2609dfd354ec8e407b21820c41d312948 --local-dir weights
```

| Folder | Role | Parameters |
|---|---|---|
| `weights/` | First solver: Qwen3-1.7B with our training merged in | 1,720,574,976 |
| `weights/second/` | Second solver: a LoRA adapter for the first one | 69,730,304 |
| `weights/checker/` | Checker: a LoRA adapter for the first solver | 34,865,152 |

The SHA-256 hashes are in [logs/weights_sha256.txt](logs/weights_sha256.txt); check them with
`cd weights && sha256sum -c ../logs/weights_sha256.txt`.

## 2. Run inference (offline)

```bash
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

This writes `predictions.csv`, `generations.jsonl` and `run_info.json`.

To watch both solvers and the checker work on a single puzzle, also on a laptop:

```bash
python ask.py --weights-dir weights/ --file data/final_test.jsonl --id ft1039
```

```text
written by      answer        the checker says
first solver    2              19.44% right  ####                   0.24 votes
first solver    2              19.44% right  ####                   0.24 votes
second solver   27             96.84% right  ###################   20.09 votes

plain majority:   2
checker's votes:  27
correct answer:   27
```

What `solve.py` does:

1. Hashes the weights, counts the parameters of all three roles, and loads the model once.
2. **Solve:** every puzzle gets two solutions from the first solver and one from the second.
3. **Judge:** the checker reads the puzzle with each finished solution and answers one question with yes or no: is the final
   answer of this solution right?
4. **Vote:** with the checker's log-odds `d` for "yes", a solution counts `exp(min(d, 3))` votes: 20 when the checker is sure
   that it is right, almost none when it is sure that it is wrong.
5. A puzzle is finished when its best answer is 20 votes ahead. The others get more solutions, in up to seven more rounds.

The three roles share one network in GPU memory. The script adds the change of an adapter to the weights in place and later
restores them bit for bit, because vLLM's own adapter mode made generation 3.5 times slower on a T4.

Every answer is copied from an `ANSWER:` line that the model wrote, in a generation of at most 1,024 new tokens. The code
never reads or parses the puzzle text: there is no solver, router, retrieval or tool. No new solutions are started after 100
minutes; checking the last ones takes a few minutes more, so the slowest run we measured (one Kaggle T4) ended after 108 of
the 120 minutes. If a part fails, the script goes on without it: no second solver, no checker (plain majority), or
transformers instead of vLLM.

## 3. Reproduce the submitted weights (two free Kaggle sessions)

Open [`reproduce.ipynb`](reproduce.ipynb) on Kaggle, choose **GPU T4 x2**, turn the internet on, and use **Save & Run All**,
once with `WHAT = "solvers"` and once with `WHAT = "checker"`. Or, in a terminal on the same machine:

```bash
pip uninstall -y torchao          # Kaggle's old torchao breaks PEFT
bash reproduce.sh solvers         # both solvers, about 4 hours
bash reproduce.sh checker         # the checker, about 7.5 hours; "all" does both, about 10.5 hours
```

[`reproduce.sh`](reproduce.sh) starts from the original Qwen3-1.7B and lists every step with its settings. It only uses
training files that are in this repository. The configuration, loss and learning-rate log, hardware, GPU hours and hashes of
our own runs are in [`logs/`](logs/). GPU training is not bit-exact, so a new run gives slightly different weights.

| Step | Training file | Examples | GPU hours (T4) | Log |
|---|---|---|---|---|
| Solver, part 1 | `part1_right.jsonl.gz` | 30,094 right solutions | 2.5 | [part1](logs/part1) |
| Part 2 = **first solver** | `part2_right.jsonl.gz` | 22,211 right solutions | 2.2 | [part2](logs/part2) |
| Part 3 = **second solver** | `part3_pairs.jsonl.gz` | 9,353 pairs, one right and one wrong | 3.2 | [part3](logs/part3) |
| Previous solver, on which the checker takes its first two lessons | `final_train_b.jsonl.gz` | 32,847 right solutions | 2.9 | [final_b](logs/final_b) |
| Checker, lesson 1 | `check1.jsonl.gz` | 17,272 judged solutions | 1.8 | [check1](logs/check1) |
| Checker, lesson 2 | `check2.jsonl.gz` | 22,058 judged solutions | 2.4 | [check2](logs/check2) |
| Lesson 3 = **checker** | `check3.jsonl.gz` | 31,871 judged solutions | 5.3 | [check3](logs/check3) |

## 4. How the training data was made

A practised copy of the same model wrote almost all solutions. Worked solutions by a program are used only for the few given
types that the original model cannot start on its own.

| Step | Command | Hardware | Log |
|---|---|---|---|
| 1. Make puzzles with one provable answer: 137 new families for training, 24 held out | `python -m datagen.pool`, `datagen.rl_pool`, `datagen.rl_pool2`, `datagen.multiple_choice` | laptop CPU | |
| 2. Starter lesson: 6,298 correct attempts of the original model and 12,500 worked solutions | `sample.py`, `make_sft.py`, `train_po.py` | free Kaggle T4s, H100 | [stage1](logs/stage1) |
| 3. First practice: reinforcement learning, reward 1 for a right `ANSWER:` line and 0 otherwise | `train_rl.py` | one H100 (Modal, free credits) | [practice](logs/practice) |
| 4. It writes 104,000 attempts at 26,000 puzzles; they become part 1 and the checker's lessons 1 and 2 | `sample.py`, `make_final_data.py`, `make_check_data.py` | the same H100 | |
| 5. Second practice, from part 1, on what it still gets wrong | `train_rl.py` | one H100 | [practice_2](logs/practice_2) |
| 6. It writes 130,000 attempts at 25,000 puzzles; they become part 2, part 3 and lesson 3 | `sample.py`, `make_final_data.py`, `make_pairs.py`, `make_check_data.py` | the same H100 | |
| 7. Train the submitted weights from the original model | section 3 | free Kaggle and Colab T4s | |

The full commands are in `make_training_files.sh` and at the top of each script. The practised models only write data and are not submitted. All
puzzles, attempts and training files are included, so section 3 does not depend on the H100. `bash make_training_files.sh`
rebuilds the training files from the attempts, and `python check_data.py` shows that no puzzle of the locked test and no
held-out family is in any of them.

## 5. What is in the repository

| Path | Purpose |
|---|---|
| `solve.py` | Inference: two solvers, one checker, voting in rounds |
| `checker.py` | The question that turns the model into a checker, shared by training and inference |
| `ask.py` | Watch both solvers and the checker work on one puzzle |
| `reproduce.sh`, `reproduce.ipynb` | Train the submitted weights on two free T4s |
| `train_po.py` | Trains the solvers: right solutions, or pairs of a right and a wrong one |
| `train_check.py`, `score_check.py` | Train the checker, and score stored solutions with it |
| `merge_lora.py`, `combine_lora.py` | Merge an adapter into the weights; add or subtract adapters |
| `train_rl.py` | Practice: GRPO with the TRL library |
| `sample.py`, `make_sft.py`, `make_final_data.py`, `make_pairs.py`, `make_check_data.py`, `make_worked.py` | Collect attempts and turn them into training data |
| `datagen/` | Puzzle generators: harder versions of the 8 given families and 161 new families |
| `make_training_files.sh`, `check_data.py` | Rebuild every training file from the stored attempts; leak check of all training files |
| `data/` | All puzzles, attempts and training files, evaluation sets, and the final test |
| `results/` | Raw outputs behind every number here and in the report; `python results/system.py` and `python results/table.py results/eval_sets/*.gz` print the tables |
| `logs/` | Configuration, loss and reward logs, hardware, GPU hours, weight hashes |
| `report/` | Technical report (PDF and its HTML source) |
| `surprise.py`, `soup.py`, `make_ood.py` | How surprising a training text is to the model; averaging adapters (no gain, not used); BIG-Bench-Hard puzzles |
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

- Scheduling, letter codes and seating cause almost half of the wrong answers. For two thirds of the wrong answers, none of
  the solutions was right, so no judge can help.
- Solver and checker are the same network and share blind spots: the checker sometimes approves a solution with an
  impossible step.
- Our 24 unseen families were written by us and may be easier than the organisers' hidden ones.
- The practice steps used rented H100s. Their code, logs and output are included, and the submitted weights can be retrained
  on free Kaggle GPUs without them.

Code licence: see [LICENSE](LICENSE). The base model stays under Apache-2.0.
