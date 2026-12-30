# Raw outputs behind the numbers

| Path | Contents |
|---|---|
| `eval_sets/*.jsonl.gz` | Attempts on the 1,010 development puzzles (`data/eval_sets.jsonl`) for each training variant in the report's ablation table |
| `final_test/base.jsonl.gz`, `final_test/final_b.jsonl.gz` | The locked test (`data/final_test.jsonl`): 8 attempts per puzzle of the original model and of the submitted weights |
| `final_test/solve_output/` | The locked test: the output folder of the submitted `solve.py` (`generations.jsonl` is compressed) |
| `surprise.json` | Loss per token of each kind of training text under the original model (`surprise.py`) |
| `table.py` | Prints the tables: `python results/table.py results/eval_sets/*.gz [--families]` |

One line per attempt: `id`, `set`, `family`, `ok` (1 = right answer), `p` (normalised answer), `n` (generated tokens),
`fin` (finished within the limit), `lp` (summed log-probability, where the sampler stored it), `text`.

Development sets: `seen` (200 official puzzles), `harder` (200), `held` (200) and `held2` (210) from the 24 families that
are never used for training, and `bbh` (200 BIG-Bench-Hard puzzles). `held` and `held2` together are the "unseen" column.
