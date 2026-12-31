# Data

**Training files of the submitted weights** (used by `reproduce.sh`):

| File | Contents | Trains |
|---|---|---|
| `part1_right.jsonl.gz` | 26,094 right solutions of the first practised model, 4,000 worked letter codes | Solver, part 1 |
| `part2_right.jsonl.gz` | 18,545 right solutions of the second practised model, 3,666 worked letter codes | Part 2 = first solver |
| `part3_pairs.jsonl.gz` | 9,353 pairs of a right and a wrong solution to the same puzzle, by the second practised model | Part 3 = second solver |
| `final_train_b.jsonl.gz` | 20,347 right solutions of the first practised model, 12,500 worked solutions for five given families | Previous solver, on which the checker takes its first two lessons |
| `check1.jsonl.gz`, `check2.jsonl.gz` | 17,272 and 22,058 solutions of the first practised model, labelled right or wrong | Checker, lessons 1 and 2 |
| `check3.jsonl.gz` | 31,871 solutions of the second practised model, labelled right or wrong; in 7,283 lines two solutions stand side by side | Lesson 3 = checker |

**Where they come from**

| File | Contents |
|---|---|
| `attempts_1.jsonl.gz` | 104,000 attempts of the first practised model at 26,000 puzzles: all of `pool_r5` and 11,000 random ones of `pool_rl` |
| `attempts_2_given.jsonl.gz`, `attempts_2_other.jsonl.gz` | 130,000 attempts of the second practised model at 25,000 puzzles of `pool_h2`, `pool_h2_choice` and `pool_h4` |
| `pool_rl.jsonl.gz` | 48,000 puzzles for the first practice, weighted by how much each family can still teach |
| `pool_rl4.jsonl.gz` | 12,870 puzzles for the second practice, mostly kinds that part 1 still got wrong |
| `pool_rl2.jsonl.gz` | 31,148 puzzles for the practice runs that were not used |
| `pool_h2.jsonl.gz`, `pool_h4.jsonl.gz` | 28,047 puzzles for the second collection |
| `pool_h2_choice.jsonl.gz` | 1,500 multiple-choice puzzles, answered by the letter of the option |
| `pool_r1.jsonl.gz` to `pool_r5.jsonl.gz` | 15,000 puzzles each, spread evenly over the families |
| `stage1.jsonl.gz` | Starter lesson before the first practice: 6,298 right attempts of the original model, 12,500 worked solutions |
| `family_rates.json`, `family_rates_2.json` | How often the original and the practised model solve each family: weights of the practice pools |

`bash make_training_files.sh` rebuilds the six new training files from the attempts and compares them with the ones here.
`python check_data.py` shows that no puzzle of the locked test and no held-out family is in any of them.

**Tests**

| File | Contents | Used for |
|---|---|---|
| `final_test.jsonl` | 1,280 puzzles | The locked test, only for the final table |
| `eval_sets.jsonl` | 1,010 development puzzles | Every choice we made |
| `eval_bbh.jsonl` | 200 BIG-Bench-Hard puzzles, converted by `make_ood.py` (also part of `eval_sets.jsonl`) | Evaluation only |

**Other files**

| File | Contents |
|---|---|
| `train.jsonl.gz`, `dev.jsonl`, `dev_unlabeled.jsonl` | The organisers' starter kit: seen-type puzzles and worked solutions |
| `final_train_a.jsonl.gz` | The recipe of `final_train_b` on another draw, to see how much the result varies |
| `train_mix.jsonl.gz`, `eval_local.jsonl` | Training mix (not used any more) and local test of our first version; 600 development puzzles come from `eval_local.jsonl` |

In a training file, a line holds the puzzle (`question`), its `family`, its `source` and the solution: `good.text` (and
`bad.text` in pairs) for the solvers, `solution` with the label `right` for the checker. In an attempts file, `id` points to
the puzzle in its pool, `ok` is 1 if the official normaliser accepted the answer, and `n` is the number of tokens.
