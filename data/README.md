# Data

| File | Contents | Used for |
|---|---|---|
| `final_train_b.jsonl.gz` | 20,347 checked solutions written by the practised model and 12,500 worked solutions for five known families | **Training of the submitted weights** |
| `final_train_a.jsonl.gz` | The same recipe, another draw: 20,245 and 12,500 solutions | Second run, to see how much the result varies (`logs/final_a`) |
| `stage1.jsonl.gz` | 6,298 correct attempts of the original model and 12,500 worked solutions for five known families | Starter lesson before practice |
| `pool_rl.jsonl.gz` | 48,000 puzzles with computed answers, weighted by how much each family can still teach | Practice (reinforcement learning) |
| `pool_r1.jsonl.gz` to `pool_r5.jsonl.gz` | 15,000 puzzles each, spread evenly over the families | First attempts, comparison runs, final solutions |
| `family_rates.json` | How often the original model solves each family | Weights of the practice pool |
| `eval_sets.jsonl` | 1,010 development puzzles | Every choice we made |
| `final_test.jsonl` | 1,280 puzzles | The final table only |
| `eval_bbh.jsonl` | 200 BIG-Bench-Hard puzzles, converted by `make_ood.py` (also part of `eval_sets.jsonl`) | Evaluation only |
| `train.jsonl.gz`, `dev.jsonl`, `dev_unlabeled.jsonl` | The organisers' starter kit | Seen-type puzzles and worked solutions |
| `train_mix.jsonl.gz`, `eval_local.jsonl` | Training mix and local test of our first submission (commit `c779120`) | 600 development puzzles come from `eval_local.jsonl` |

`python -m datagen.final_test` stops a question from entering the final test if it occurs in any other file here.

The practised model wrote its solutions for 26,000 puzzles: all of `pool_r5.jsonl.gz` and 11,000 puzzles drawn at random
from `pool_rl.jsonl.gz`. The two final training files are
different draws, but not strictly separate: 1,465 lines (4%) are the same in both, mostly worked solutions.

In every training file, a line holds the puzzle (`question`), its `family`, its `source` and the solution (`good.text`).
