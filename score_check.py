"""Ask the checker about stored attempts: probability of "yes" for each one.

python score_check.py --model weights --adapter runs/check/adapter --data data/eval_sets.jsonl --attempts results/eval_sets/final_b.jsonl.gz --out checks.jsonl.gz [--part 0/2]
python score_check.py ... --versus checks.jsonl.gz --out versus.jsonl.gz

With --versus and the scores of a first run, the best solutions of the strongest different answers to a puzzle are shown side
by side, in both orders.
"""
import argparse
import collections
import gzip
import itertools
import json
import math
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from checker import check_prompt, versus_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--data", required=True)
    ap.add_argument("--attempts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch-tokens", type=int, default=12000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--versus", nargs="*", default=[], help="scores of single solutions")
    ap.add_argument("--top", type=int, default=3, help="number of different answers that are compared with each other")
    a = ap.parse_args()
    op = lambda p: gzip.open(p, "rt") if p.endswith("gz") else open(p)
    Q = {r["id"]: r["question"] for r in map(json.loads, op(a.data))}
    cnt, T = {}, []                                                  # T: (what goes into the output line, prompt)
    for l in op(a.attempts):
        x = json.loads(l)
        k = cnt[x["id"]] = cnt.get(x["id"], -1) + 1
        if x["fin"] and x["p"]:
            T.append((dict(id=x["id"], k=k, ok=x["ok"]), x))
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.versus:
        D = {(r["id"], r["k"]): r["d"] for f in a.versus for r in map(json.loads, op(f))}
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for m, x in T:
            if (m["id"], m["k"]) in D:
                by[m["id"]][x["p"]].append((D[m["id"], m["k"]], m["k"], x))
        T = []
        for q, answers in by.items():
            best = sorted(answers.values(), key=lambda v: -sum(math.exp(min(d, 3)) for d, _, _ in v))[:a.top]
            best = [max(v, key=lambda z: (z[0], -z[1])) for v in best]
            for (_, k, x), (_, j, y) in itertools.permutations(best, 2):
                T.append((dict(id=q, k=k, j=j, ok=x["ok"], ok_other=y["ok"]), versus_prompt(tok, Q[q], x["text"], y["text"])))
    else:
        T = [(m, check_prompt(tok, Q[m["id"]], x["text"])) for m, x in T]
    i, n = map(int, a.part.split("/"))
    T = T[i::n][:a.limit or None]
    yes, no = (tok(w, add_special_tokens=False)["input_ids"][0] for w in ("yes", "no"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.bfloat16, device_map={"": dev}, attn_implementation="sdpa")
    if a.adapter:
        m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
    m.eval()
    I = [tok(s, add_special_tokens=False)["input_ids"] for _, s in T]
    order, b, t0, done = sorted(range(len(T)), key=lambda j: -len(I[j])), 0, time.time(), 0
    with gzip.open(a.out, "wt") as f, torch.inference_mode():
        while b < len(order):
            L = len(I[order[b]])
            J = order[b:b + max(1, a.batch_tokens // L)]
            ids, att = torch.full((len(J), L), tok.pad_token_id), torch.zeros((len(J), L), dtype=torch.long)
            for r, j in enumerate(J):
                ids[r, :len(I[j])], att[r, :len(I[j])] = torch.tensor(I[j]), 1
            ids, att = ids.to(dev), att.to(dev)
            h = m.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[torch.arange(len(J), device=dev), att.sum(1) - 1]
            z = m.lm_head(h).float()
            for j, d in zip(J, (z[:, yes] - z[:, no]).tolist()):
                f.write(json.dumps(dict(T[j][0], d=round(d, 4))) + "\n")
            b, done = b + len(J), done + int(att.sum())
    print(f"{len(T)} prompts, {done} tokens, {done / (time.time() - t0):.0f} tokens/s", flush=True)


if __name__ == "__main__":
    main()
