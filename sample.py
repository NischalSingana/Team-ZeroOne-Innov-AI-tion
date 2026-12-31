"""Checked attempts with vLLM, for scoring adapters on the evaluation sets and for collecting correct solutions for a pool.

python sample.py --model weights/base --data data/eval_sets.jsonl --n 4 --temp 0.6 --out ev base=none rl=runs/rl/adapter
python sample.py --model weights/base --data data/pool_rl.jsonl.gz --n 4 --temp 0.8 --out harvest rl=runs/rl/adapter
One output line per attempt: puzzle id, correct?, finished?, token count, summed log-probability, text.
"""
import argparse
import gzip
import json
import os
import time

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")        # its sampler needs a CUDA compiler at start-up

from transformers import AutoTokenizer  # noqa: E402

from evaluate import extract_answer, normalize_answer  # noqa: E402

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters", nargs="+", help="name=folder, or name=none for the base model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4, help="attempts per puzzle")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--max-rank", type=int, default=64)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first puzzles of the file")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--block", type=int, default=0, help="save after every so many puzzles, so that a long run cannot be lost")
    a = ap.parse_args()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    new = torch.cuda.get_device_capability()[0] >= 8                 # a T4 has no bfloat16
    big = torch.cuda.get_device_properties(0).total_memory > 60e9
    rows = [json.loads(l) for l in (gzip.open(a.data, "rt") if a.data.endswith("gz") else open(a.data)) if l.strip()]
    rows = rows[a.skip:a.skip + a.limit] if a.limit else rows[a.skip:]
    tok = AutoTokenizer.from_pretrained(a.model)
    P = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    lora = {} if all(x.endswith("=none") for x in a.adapters) else dict(enable_lora=True, max_loras=1, max_lora_rank=a.max_rank)
    llm = LLM(model=a.model, dtype="bfloat16" if new else "float16", max_model_len=2048, gpu_memory_utilization=0.9, max_num_seqs=1024 if big else 512 if new else 256, enable_prefix_caching=True, seed=a.seed, **lora)
    os.makedirs(a.out, exist_ok=True)
    for k, x in enumerate(a.adapters):
        name, d = x.split("=", 1)
        t = time.time()
        good = tot = done = 0
        B = a.block or len(rows)
        with gzip.open(f"{a.out}/{name}.jsonl.gz", "wt") as f:
            for b in range(0, len(rows), B):
                outs = llm.generate(P[b:b + B], SamplingParams(n=a.n, temperature=a.temp, top_p=a.top_p, max_tokens=a.max_new, seed=a.seed, logprobs=0), lora_request=None if d == "none" else LoRARequest(name, k + 1, d), use_tqdm=False)
                for r, o in zip(rows[b:b + B], outs):
                    g = normalize_answer(r["answer"], r["answer_type"])
                    for c in o.outputs:
                        fin = int(c.finish_reason == "stop")
                        try:
                            p = normalize_answer(extract_answer(c.text), r["answer_type"])
                        except IndexError:
                            p = ""
                        ok = int(p != "" and p == g and fin)
                        same = int(tok(c.text, add_special_tokens=False)["input_ids"] == [t for t in c.token_ids if t != 151645])
                        f.write(json.dumps(dict(id=r["id"], set=r.get("set") or r.get("split") or r.get("source"), family=r["family"], ok=ok, p=p, n=len(c.token_ids), fin=fin, lp=round(c.cumulative_logprob or 0.0, 3), same=same, text=c.text), ensure_ascii=False) + "\n")
                        good, tot = good + ok, tot + len(c.token_ids)
                f.flush()
                done += len(outs)
                if a.block:
                    print(f"[{time.time() - t:.0f}s] {done}/{len(rows)} puzzles, {good / done / a.n:.3f} correct", flush=True)
        dt = time.time() - t
        print(f"{name}: {good / len(rows) / a.n:.3f} correct, {tot / len(rows) / a.n:.0f} tokens per attempt, {tot / dt:.0f} tokens/s, {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
