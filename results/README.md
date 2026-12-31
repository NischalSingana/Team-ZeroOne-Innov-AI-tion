# Raw outputs behind the numbers

`python results/system.py` recomputes every number about the whole system (10 seconds), and
`python results/table.py results/eval_sets/*.gz [--families]` the table of training variants.

| Path | Contents |
|---|---|
| `final_test/solve_output/` | The output folder of the submitted `solve.py` for 2,000 puzzles on one Tesla T4: the 1,280 of the locked test (`ft...`) and 720 development puzzles (`ev...`), with the console log |
| `final_test/previous/` | The locked test with our previous system (one solver, majority vote), on an H100 and on a T4 |
| `final_test/base.jsonl.gz`, `final_test/final_b.jsonl.gz` | The locked test: 8 attempts per puzzle of the original model and of the previous solver |
| `eval_sets/*.jsonl.gz` | Attempts on the development puzzles (`data/eval_sets.jsonl`) for each training variant in the report's table |
| `tuning_run/` | 8 solutions to each of 810 development puzzles, 4 by each solver, with the checker's log-odds: the source of the voting settings and of the comparison of the two solvers. The run stopped at its time limit before every solution was judged; `judged_later.jsonl.gz` holds the missing 1,597 judgements |
| `checker/` | Log-odds of the three checkers for the stored attempts in `eval_sets/final_b.jsonl.gz`, and of the final checker placed on four versions of the model (`check3_placed_on_*`; `k` = 0, 2, 4 are the attempts of a puzzle in `eval_sets/part2.jsonl.gz`, 1, 3, 5 those in `part3.jsonl.gz`) |
| `surprise.json` | Loss per token of each kind of training text under the original model (`surprise.py`) |

`generations.jsonl` has one line per solution (`id`, `sample`, `solver`, `n_tokens`, `text`) and one per judgement
(`check <sample>`, with `log_odds`). The other attempt files have one line per attempt: `id`, `set`, `family`, `ok` (1 = right
answer), `p` (normalised answer), `n` (generated tokens), `fin` (finished within the limit), `lp` (summed log-probability,
where the sampler stored it), `text`.

Development sets: `seen` (200 official puzzles), `harder` (200), `held` (200) and `held2` (210) from the 24 families that
are never used for training, and `bbh` (200 BIG-Bench-Hard puzzles). `held` and `held2` together are the "unseen" column.
