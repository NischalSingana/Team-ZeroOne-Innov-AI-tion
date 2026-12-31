# Training logs

**The submitted weights** (all on free GPUs, in the order of `reproduce.sh`):

| Folder | Run | Hardware | GPU hours |
|---|---|---|---|
| `part1/` | Solver, part 1: `data/part1_right.jsonl.gz`, starting from Qwen3-1.7B | 2 x T4 (Kaggle) | 2.53 |
| `part2/` | **First solver**: continues part 1 on `data/part2_right.jsonl.gz` | 2 x T4 (Kaggle) | 2.25 |
| `part3/` | **Second solver**: continues part 2 on `data/part3_pairs.jsonl.gz` | 2 x T4 (Kaggle) | 3.22 |
| `final_b/` | Our previous solver, on which the checker took its first two lessons: `data/final_train_b.jsonl.gz` | 2 x T4 (Kaggle) | 2.91 |
| `check1/` | Checker, lesson 1: `data/check1.jsonl.gz` | 2 x T4 (Kaggle) | 1.83 |
| `check2/` | Checker, lesson 2: `data/check2.jsonl.gz` | 1 x T4 (Colab) | 2.35 |
| `check3/` | **Checker**, lesson 3, on top of part 1: `data/check3.jsonl.gz` | 2 x T4 (Kaggle) | 5.31 |

**The models that wrote the training data** (reinforcement learning: reward and loss per step in `log.jsonl`, scores on the
development puzzles in `evals.jsonl`, configuration in `train_config.json`):

| Folder | Run | Hardware | GPU hours |
|---|---|---|---|
| `stage1/` | Starter lesson before the first practice, on `data/stage1.jsonl.gz` | 1 x H100 80 GB (Modal) | 0.09 |
| `practice/` | First practice; its model wrote `data/attempts_1.jsonl.gz` | 1 x H100 80 GB (Modal) | 3.51 |
| `practice_2/` | Second practice, from part 1; its model wrote `data/attempts_2_*.jsonl.gz` | 1 x H100 80 GB (Modal) | 1.65 |
| `practice_not_used_1/`, `practice_not_used_2/` | Two runs that gave nothing: one fell from 0.67 to 0.60, the other stayed flat | 1 x H100 80 GB (Modal) | 0.75, 2.83 |

**Comparison runs** for the report's tables:

| Folder | Run | Hardware | GPU hours |
|---|---|---|---|
| `ablation_worked_only/`, `ablation_own_only/`, `ablation_pairs/` | Worked solutions only; own correct attempts only; right and wrong attempts as pairs | 2 x T4 (Kaggle) | 0.97, 0.63, 0.58 |
| `trial_a/`, `trial_c/` | Small trials with the solutions of an early practised model: without and with worked solutions | 2 x T4 (Kaggle) | 0.41, 1.41 |
| `final_a/` | The recipe of `final_b` on another draw of the data, to see how much the result varies | 2 x T4 (Kaggle) | 2.86 |

Each training folder holds `train_config.json` (command, arguments, data hash, package versions), `log_history.jsonl`
(loss and learning rate every 10 steps) and `run_summary.json` (time, GPU hours, SHA-256 of the adapter). The commands show
the file names we used at that time: `trial_d` is now `part1_right`, and `check_train`, `check_train2`, `check_train3` are
now `check1`, `check2`, `check3`. Kaggle unpacks some uploaded `.gz` files, so a few data hashes are those of the unpacked file.

`weights_sha256.txt` lists the submitted files. `model-0000*.safetensors` is Qwen3-1.7B with the adapter of part 2 merged in
(`merge_lora.py`). `second/` is the difference between the adapters of part 3 and part 2 (`combine_lora.py`), so it can be
worn on top of the first solver. `checker/` is the adapter of `check3`.
