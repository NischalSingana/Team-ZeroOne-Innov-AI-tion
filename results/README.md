# Raw outputs behind the numbers

The local test (`data/eval_local.jsonl`, 600 puzzles) is split in two: puzzles 1, 3, 5, … form the *development half*,
which we used to design the voting rule. Puzzles 2, 4, 6, … form the *test half*, on which we ran the final `solve.py`.

| File | Contents |
|---|---|
| `zeroshot_predictions.csv`, `zeroshot_generations.jsonl.gz` | Qwen3-1.7B without our adapter, greedy, all 600 puzzles |
| `dev_half_tuned_8samples.jsonl.gz` | 8 samples per puzzle from the tuned voice, development half |
| `test_half/` | Output of the final `solve.py` on the test half: predictions, generations, run_info, score |
| `test_half_zeroshot_8samples_part.jsonl.gz` | 8 zero-shot samples for the 129 test puzzles that stopped after round 1; the other 171 are in `test_half/` (voice `base`) |
| `kaggle_mix_ablation.json` | The two training-mix arms from Kaggle |
| `bbh/` | Greedy answers on 100 BIG-Bench-Hard puzzles, zero-shot and tuned |
| `summary.json` | Every score in the report, computed from the files above |
