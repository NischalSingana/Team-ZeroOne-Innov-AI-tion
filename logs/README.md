# Training logs

| Folder | Run | Hardware | GPU hours |
|---|---|---|---|
| `final_b/` | **The submitted weights**: LoRA training on `data/final_train_b.jsonl.gz`, starting from Qwen3-1.7B | 2 x T4 (Kaggle, free) | 2.91 |
| `final_a/` | The same recipe on another draw of the data, to see how much the result varies | 2 x T4 (Kaggle, free) | 2.86 |
| `practice/` | Reinforcement learning of the model that wrote the final training data: reward and loss per step (`log.jsonl`), scores every 40 steps (`evals.jsonl`), configuration (`train_config.json`) | 1 x H100 80 GB (Modal) | 3.5 |
| `stage1/` | Starter lesson before practice, on `data/stage1.jsonl.gz` | 1 x H100 80 GB (Modal) | 0.09 |
| `ablation_worked_only/`, `ablation_own_only/`, `ablation_pairs/` | Ablations: worked solutions only, own correct attempts only, right and wrong attempts as preference pairs | 2 x T4 (Kaggle) | 0.97, 0.63, 0.58 |
| `trial_a/`, `trial_c/` | Small final-stage trials with the solutions of an early practised model (step 80): without and with the worked solutions | 2 x T4 (Kaggle) | 0.41, 1.41 |

Each training folder holds `train_config.json` (command, arguments, data hash, package versions), `log_history.jsonl`
(loss and learning rate every 10 steps) and `run_summary.json` (time, GPU hours, SHA-256 of the adapter).
`weights_sha256.txt` lists the submitted files: the base weights with the `final_b` adapter merged in by `merge_lora.py`.

Kaggle unpacks uploaded `.gz` files, so the data hash in `final_b/train_config.json` is that of the unpacked
`final_train_b.jsonl`.
