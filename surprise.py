"""How surprising is each kind of training text to the original model? Mean loss per token of the solution.

python surprise.py --model weights/base --data data/stage1.jsonl.gz --n 10
"""
import argparse
import collections
import gzip
import json
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from solve import SYSTEM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--n", type=int, default=10, help="solutions per group")
ap.add_argument("--out", default="results/surprise.json")
a = ap.parse_args()
random.seed(0)
G = collections.defaultdict(list)
for r in map(json.loads, gzip.open(a.data, "rt")):
    G["worked: " + r["family"] if r["source"].startswith("worked") else "own: " + r["source"]].append(r)
tok = AutoTokenizer.from_pretrained(a.model)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev).eval()
out = {}
for g in sorted(G):
    n = loss = high = 0
    for r in random.sample(G[g], a.n):
        p = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        x, y = tok(p)["input_ids"], tok(r["good"]["text"], add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            z = m(torch.tensor([x + y], device=dev)).logits[0, len(x) - 1:-1]
        e = torch.nn.functional.cross_entropy(z, torch.tensor(y, device=dev), reduction="none")
        loss, n, high = loss + e.sum().item(), n + len(y), high + int((e > 2).sum())
    out[g] = dict(loss_per_token=round(loss / n, 3), share_above_2=round(high / n, 3), tokens=n)
    print(g, out[g], flush=True)
json.dump(out, open(a.out, "w"), indent=1)
