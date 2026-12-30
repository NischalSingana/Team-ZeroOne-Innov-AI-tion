"""Ask the model one puzzle and watch it work, word by word.

python ask.py --weights-dir weights "Ravi is older than Sita. Sita is older than Tara. Who is the youngest?"
python ask.py --weights-dir weights --file data/final_test.jsonl --id ft0007
"""
import argparse
import json
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("puzzle", nargs="?")
ap.add_argument("--weights-dir", required=True)
ap.add_argument("--file", help="take the puzzle from a .jsonl file")
ap.add_argument("--id")
ap.add_argument("--max-new", type=int, default=1024)
a = ap.parse_args()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer  # noqa: E402
from transformers.utils import logging  # noqa: E402

from solve import SYSTEM  # noqa: E402

logging.disable_progress_bar()
gold = None
if a.file:
    r = next(r for r in map(json.loads, open(a.file)) if r["id"] == a.id)
    a.puzzle, gold = r["question"], r.get("answer")
tok = AutoTokenizer.from_pretrained(a.weights_dir)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(a.weights_dir, dtype=torch.float16 if dev != "cpu" else torch.float32).to(dev).eval()
p = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": a.puzzle}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
x = tok(p, return_tensors="pt").to(dev)
print(f"\nPUZZLE\n{a.puzzle}\n\nMODEL ({sum(q.numel() for q in model.parameters()):,} parameters)", flush=True)
t = time.time()
with torch.no_grad():
    y = model.generate(**x, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None, top_k=None, streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=True))
n = y.shape[1] - x["input_ids"].shape[1]
print(f"\n{n} tokens in {time.time() - t:.1f} s" + (f"   (correct answer: {gold})" if gold is not None else ""))
