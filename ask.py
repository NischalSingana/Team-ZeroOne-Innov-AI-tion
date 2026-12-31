"""Watch the system solve one puzzle: both solvers write solutions, the checker judges each one, and the votes decide.

python ask.py --weights-dir weights "Ravi is older than Sita. Sita is older than Tara. Who is the youngest?"
python ask.py --weights-dir weights --file data/final_test.jsonl --id ft0281 --rounds 2

Runs with plain transformers on an NVIDIA GPU, an Apple laptop or a CPU. solve.py does the same for thousands of puzzles.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("puzzle", nargs="?")
ap.add_argument("--weights-dir", required=True)
ap.add_argument("--file", help="take the puzzle from a .jsonl file")
ap.add_argument("--id")
ap.add_argument("--rounds", type=int, default=1, help="each round: two solutions by the first solver, one by the second")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--quiet", action="store_true", help="show only the answers, not the text of the solutions")
a = ap.parse_args()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer  # noqa: E402
from transformers.utils import logging  # noqa: E402

from checker import check_prompt  # noqa: E402
from solve import SYSTEM, extract_answer, key  # noqa: E402

logging.disable_progress_bar()
gold = None
if a.file:
    r = next(r for r in map(json.loads, open(a.file)) if r["id"] == a.id)
    a.puzzle, gold = r["question"], r.get("answer")
tok = AutoTokenizer.from_pretrained(a.weights_dir)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(a.weights_dir, dtype=torch.float16 if dev != "cpu" else torch.float32).to(dev).eval()
n_params = sum(p.numel() for p in model.parameters())
model = PeftModel.from_pretrained(model, f"{a.weights_dir}/second", adapter_name="second")
model.load_adapter(f"{a.weights_dir}/checker", "checker")
n_params += sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
yes, no = (tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "no"))


def role(name):
    """The first solver is the model without an adapter."""
    if name == "first":
        return model.disable_adapter()
    model.set_adapter(name)
    return contextlib.nullcontext()


def write(name):
    p = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": a.puzzle}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(p, return_tensors="pt").to(dev)
    with role(name), torch.no_grad():
        y = model.generate(**x, max_new_tokens=1024, do_sample=True, temperature=0.6, top_p=0.95, streamer=None if a.quiet else TextStreamer(tok, skip_prompt=True, skip_special_tokens=True))
    return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)


def judge(solution):
    """Log-odds of the checker for: the final answer of this solution is right."""
    with role("checker"), torch.no_grad():
        z = model(**tok(check_prompt(tok, a.puzzle, solution), return_tensors="pt").to(dev)).logits[0, -1].float()
    return float(z[yes] - z[no])


color = lambda c, t: f"\033[{c}m{t}\033[0m" if sys.stdout.isatty() else t


def line(x):
    name, answer, p, v = x
    return f"{name + ' solver':16}{answer:14}" + color(32 if p > .5 else 31, f"{p:7.2%} right  {'#' * round(20 * p):21}") + f"{v:6.2f} votes"


torch.manual_seed(a.seed)
print(f"\nPUZZLE\n{a.puzzle}\n\nOne model, three roles, {n_params:,} parameters, on {dev}", flush=True)
votes, count, lines, t = defaultdict(float), defaultdict(int), [], time.time()
for name in ["first", "first", "second"] * a.rounds:
    if not a.quiet:
        print(color(36, f"\n--- the {name} solver writes"), flush=True)
    text = write(name)
    answer = extract_answer(text)
    if not answer:
        print(f"{name} solver did not finish", flush=True)
        continue
    d = judge(text)
    votes[key(answer)] += math.exp(min(d, 3.0))
    count[key(answer)] += 1
    lines.append((name, answer, 1 / (1 + math.exp(-d)), math.exp(min(d, 3.0))))
    print(line(lines[-1]) if a.quiet else color(36, "--- the checker reads it: ") + color(32 if d > 0 else 31, f"{lines[-1][2]:.2%} right"), flush=True)
if not a.quiet:
    print(f"\n{'written by':16}{'answer':14}the checker says", *map(line, lines), sep="\n")
show = lambda c: next(x[1] for x in lines if key(x[1]) == max(c, key=c.get)) if c else "none"
print(f"\nplain majority:   {show(count)}\n" + color("1;32", f"checker's votes:  {show(votes)}") + (f"\ncorrect answer:   {gold}" if gold is not None else "") + f"\n{time.time() - t:.0f} seconds")
