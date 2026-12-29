# Raw outputs behind the numbers

The local test (`data/eval_local.jsonl`, 600 puzzles) is split in two: puzzles 1, 3, 5, … form the *development half*,
which we used to design the voting rule. Puzzles 2, 4, 6, … form the *test half*, on which we ran the final `solve.py`.

| File | Contents |
|---|---|
| `zeroshot_predictions.csv`, `zeroshot_generations.jsonl.gz` | Qwen3-1.7B without our adapter, greedy, all 600 puzzles |
| `dev_half_tuned_8samples.jsonl.gz` | 8 samples per puzzle from the tuned voice, development half |
| `test_half/` | Output of the final `solve.py` on the test half: predictions, generations, run_info, score |
| `bbh/` | Greedy answers on 100 BIG-Bench-Hard puzzles, zero-shot and tuned |
| `summary.json` | Every score in the report, computed from the files above |
