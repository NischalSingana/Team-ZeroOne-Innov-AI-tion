"""Evaluate several adapters / LoRA scales / voting policies with one vLLM process (evaluation only, needs labels).

python ablation_eval.py --base weights/base --out out/ablation \
    --job main:runs/main/adapter:1.0:greedy:data/eval_local.jsonl --job main:runs/main/adapter:1.0:sample8:data/eval_local.jsonl

A job is name:adapter-folder:scale:mode:labels[:every k-th puzzle]. The adapter folder may be "none" (zero-shot).
scale multiplies the LoRA update (weight-space interpolation between the base model and the fine-tuned one).
mode is greedy or sampleN (N samples at temperature 0.6, saved so that voting policies can be compared offline).
"""
import argparse
import csv
import json
import os
import shutil
import time

import evaluate
from solve import MAX_NEW_TOKENS, SYSTEM, extract_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job", action="append", required=True)
    ap.add_argument("--mem", type=float, default=0.88)
    a = ap.parse_args()
    T0 = time.time()

    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(model=a.base, dtype="bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16", max_model_len=4096, gpu_memory_utilization=a.mem,
              max_num_seqs=256, enable_prefix_caching=True, enable_lora=True, max_lora_rank=32, max_loras=1, seed=0)
    tok = llm.get_tokenizer()
    print(f"[{time.time() - T0:.0f}s] ready", flush=True)
    ids = {}


    def request(adapter, scale):
        if adapter == "none":
            return None
        d = f"{a.out}/_adapters/{adapter.strip('/').replace('/', '_')}_{scale}"
        if d not in ids:
            os.makedirs(d, exist_ok=True)
            for f in os.listdir(adapter):
                if os.path.isfile(f"{adapter}/{f}"):
                    shutil.copy(f"{adapter}/{f}", d)
            c = json.load(open(f"{d}/adapter_config.json"))
            c["lora_alpha"] = c["lora_alpha"] * scale
            json.dump(c, open(f"{d}/adapter_config.json", "w"))
            ids[d] = len(ids) + 1
        return LoRARequest(d, ids[d], os.path.abspath(d))


    for job in a.job:
        name, adapter, scale, mode, labels, *k = job.split(":")
        rows = [json.loads(l) for l in open(labels)][:: int(k[0]) if k else 1]
        n = 1 if mode == "greedy" else int(mode.replace("sample", ""))
        P = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
        sp = SamplingParams(n=n, temperature=0.0 if mode == "greedy" else 0.6, top_p=1.0 if mode == "greedy" else 0.95, max_tokens=MAX_NEW_TOKENS, seed=0)
        t = time.time()
        outs = llm.generate(P, sp, lora_request=request(adapter, float(scale)), use_tqdm=False)
        dt = time.time() - t
        d = f"{a.out}/{name}_{scale}_{mode}_{os.path.basename(labels).split('.')[0]}"
        os.makedirs(d, exist_ok=True)
        toks = 0
        with open(f"{d}/predictions.csv", "w", newline="") as f, open(f"{d}/generations.jsonl", "w") as g:
            w = csv.writer(f)
            w.writerow(["id", "answer"])
            for r, o in zip(rows, outs):
                w.writerow([r["id"], extract_answer(o.outputs[0].text)])
                for s, c in enumerate(o.outputs):
                    toks += len(c.token_ids)
                    g.write(json.dumps({"id": r["id"], "sample": s, "n_tokens": len(c.token_ids), "text": c.text}, ensure_ascii=False) + "\n")
        obj, split, per = evaluate.score(evaluate.load_predictions(f"{d}/predictions.csv"), rows)
        res = {"job": job, "objective_first_sample": obj, "split": split, "family": {s: {f: v for f, v in x.items()} for s, x in per.items()},
               "n": len(rows), "mean_tokens_per_sample": toks / len(rows) / n, "seconds": round(dt), "tokens_per_s": round(toks / dt)}
        json.dump(res, open(f"{d}/score.json", "w"), indent=1)
        print("RESULT", json.dumps({k: v for k, v in res.items() if k != "family"}), flush=True)


if __name__ == "__main__":        # vLLM starts worker processes, so the guard is required
    main()
