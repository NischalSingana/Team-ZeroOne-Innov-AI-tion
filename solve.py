"""Inference: self-consistency voting in rounds with one fine-tuned Qwen3-1.7B (1.72 B parameters).

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/ is a normal Hugging Face model folder (our merged weights). For reproduction it may instead hold weights/base
and weights/adapter; the LoRA adapter is then merged into a temporary copy first.

Round 1 samples a few solutions for every puzzle. A puzzle is finished as soon as its most common ANSWER is --lead votes
ahead of the second one; the others get more samples in the next rounds, as long as there is time. The most common ANSWER
wins. The code never inspects the
puzzle text: it only passes it to the model and compares the model's own ANSWER lines. Runs offline. If vLLM cannot be
used, plain transformers takes over.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict

T0 = time.time()
MAX_NEW_TOKENS = 1024
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    """Text after the LAST 'ANSWER:' (same rule as evaluate.py)."""
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m and m[-1].strip() else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


def key(ans):
    """Format-insensitive key, used only to compare the model's own answers with each other."""
    s = re.sub(r"[*`\"'₹,%\s]", "", ans.lower()).strip(".;:!")
    if re.fullmatch(r"[+-]?\d+\.\d+", s):
        s = f"{float(s):.2f}".rstrip("0").rstrip(".")
    return s.replace("-", "") if not re.match(r"[+-]?\d", s) else s


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def weight_files(d):
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.endswith((".safetensors", ".bin", ".pt", ".gguf")))


def count_params(d):
    """Unique parameters from the safetensors headers (a stored copy of tied embeddings is counted once)."""
    from safetensors import safe_open
    tied = json.load(open(os.path.join(d, "config.json"))).get("tie_word_embeddings", False)
    n = 0
    for p in weight_files(d):
        with safe_open(p, "pt") as f:
            for k in f.keys():
                if tied and k.startswith("lm_head"):
                    continue
                c = 1
                for x in f.get_slice(k).get_shape():
                    c *= x
                n += c
    return n


class VLLM:
    name = "vllm"

    def __init__(self, path):
        # The optional FlashInfer sampler compiles code at start-up and needs a CUDA compiler; the built-in one does not.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
        import torch
        from vllm import LLM
        cap = torch.cuda.get_device_capability()[0]
        self.llm = LLM(model=path, dtype="bfloat16" if cap >= 8 else "float16", max_model_len=4096, gpu_memory_utilization=0.88,
                       max_num_seqs=256, enable_prefix_caching=True, seed=0, disable_log_stats=True)

    def __call__(self, prompts, n, temp, seed):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=MAX_NEW_TOKENS, seed=seed, logprobs=0)
        return [[(o.text, len(o.token_ids), (o.cumulative_logprob or 0.0) / max(1, len(o.token_ids))) for o in r.outputs]
                for r in self.llm.generate(prompts, sp, use_tqdm=False)]


class HF:
    name = "transformers"

    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map={"": 0}).eval()

    def __call__(self, prompts, n, temp, seed):
        import torch
        torch.manual_seed(seed)
        res = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        b, bs = 0, max(4, 64 // n)
        while b < len(order):
            ix = order[b:b + bs]
            try:
                e = self.tok([prompts[i] for i in ix], return_tensors="pt", padding=True).to(0)
                kw = dict(do_sample=True, temperature=temp, top_p=0.95) if temp else dict(do_sample=False)
                with torch.no_grad():
                    g = self.m.generate(**e, max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=n, pad_token_id=self.tok.pad_token_id, **kw)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            g = g[:, e["input_ids"].shape[1]:]
            for j, i in enumerate(ix):
                res[i] = [(self.tok.decode(x, skip_special_tokens=True), int((x != self.tok.pad_token_id).sum()), 0.0) for x in g[j * n:(j + 1) * n]]
            b += len(ix)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--rounds", default="5,3,4,4,4", help="samples per puzzle in each round; round 2 and later only for undecided puzzles")
    ap.add_argument("--lead", type=int, default=4, help="a puzzle is finished when its leading answer is this many votes ahead")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--time-limit", type=float, default=90 * 60, help="no new batch starts after this many seconds")
    ap.add_argument("--hf", action="store_true", help="use transformers instead of vLLM")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.makedirs(a.output_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8-sig") if l.strip()]
    path, tmp = a.weights_dir, None
    hashes = {os.path.relpath(p, path): sha256(p) for d in (path, os.path.join(path, "base"), os.path.join(path, "adapter")) for p in weight_files(d)}
    if os.path.isdir(os.path.join(path, "adapter")):
        from merge_lora import merge
        base = os.path.join(path, "base") if os.path.isdir(os.path.join(path, "base")) else path
        tmp = tempfile.mkdtemp(prefix="merged_")
        path = merge(base, os.path.join(path, "adapter"), tmp)
    n_params = count_params(path)
    assert n_params <= 2_000_000_000, n_params

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    engine = None
    if not a.hf:
        try:
            engine = VLLM(path)
        except Exception as e:  # noqa: BLE001
            print("vLLM unavailable, using transformers:", repr(e)[:300], flush=True)
    engine = engine or HF(path)
    print(f"[{time.time() - T0:.0f}s] {engine.name} ready, {len(rows)} puzzles, {n_params:,} parameters", flush=True)

    gens = defaultdict(list)                     # puzzle index -> [(text, tokens, mean log-probability per token)]
    late = lambda: time.time() - T0 > a.time_limit

    def run(idx, n, seed, chunk, everyone=False):
        """n samples for each puzzle in idx; everyone=True lowers n on a slow GPU so that no puzzle stays without an answer"""
        nonlocal engine
        start, made = time.time(), 0
        for b in range(0, len(idx), chunk):
            if late():
                return print("time limit reached", flush=True)
            if everyone and made:
                fits = int((T0 + a.time_limit - time.time()) * made / (time.time() - start) / (len(idx) - b))
                if fits < n:
                    n = max(1, fits)
                    print(f"[{time.time() - T0:.0f}s] slow GPU: {n} samples per puzzle from here on", flush=True)
            ix = idx[b:b + chunk]
            made += n * len(ix)
            try:
                out = engine([prompts[i] for i in ix], n, a.temp, seed + b)
            except Exception as e:  # noqa: BLE001
                if engine.name != "vllm":
                    raise
                print("vLLM stopped, using transformers:", repr(e)[:300], flush=True)
                engine = HF(path)
                out = engine([prompts[i] for i in ix], n, a.temp, seed + b)
            for i, o in zip(ix, out):
                gens[i] += o
            print(f"[{time.time() - T0:.0f}s] {b + len(ix)}/{len(idx)} puzzles x {n}", flush=True)

    def vote(i):
        """(winning key, votes ahead of the second answer); the model's own log-probability only breaks ties"""
        c, best = Counter(), defaultdict(lambda: -1e9)
        for t, _, lp in gens[i]:
            k = key(extract_answer(t))
            if k:
                c[k] += 1
                best[k] = max(best[k], lp)
        if not c:
            return "", 0
        k = max(c, key=lambda k: (c[k], best[k]))
        return k, c[k] - max([v for x, v in c.items() if x != k], default=0)

    todo, sizes, slow = list(range(len(rows))), [], engine.name != "vllm"
    if slow:                                     # one sample for everyone first, so every puzzle gets an answer
        run(todo, 1, 1, 64)
    for k, n in enumerate(map(int, a.rounds.split(","))):
        sizes.append(len(todo))
        run(todo, n, 1000 * 1000 ** k, 64 if slow else 256 if k == 0 else 128, everyone=k == 0 and not slow)
        todo = [i for i in todo if vote(i)[1] < a.lead]
        print(f"[{time.time() - T0:.0f}s] after round {k + 1}: {len(todo)} puzzles undecided", flush=True)

    tot = 0
    with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="") as f, \
            open(os.path.join(a.output_dir, "generations.jsonl"), "w") as g:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for i, r in enumerate(rows):
            k = vote(i)[0]
            w.writerow([r["id"], next((x for x in (extract_answer(t) for t, _, _ in gens[i]) if x and key(x) == k), "")])
            for s, (t, n, _) in enumerate(gens[i]):
                tot += n
                g.write(json.dumps({"id": r["id"], "sample": s, "n_tokens": min(n, MAX_NEW_TOKENS), "text": t}, ensure_ascii=False) + "\n")
    import torch
    import transformers
    info = {"n_params": n_params, "base_model": "Qwen/Qwen3-1.7B", "weight_sha256": hashes, "engine": engine.name, "n_puzzles": len(rows),
            "n_answered": sum(bool(v) for v in gens.values()), "puzzles_per_round": sizes, "mean_generated_tokens": tot / max(1, len(rows)),
            "sampling": {"rounds": a.rounds, "lead": a.lead, "temp": a.temp}, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(), "wall_seconds": round(time.time() - T0, 1)}
    json.dump(info, open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"done in {time.time() - T0:.0f}s, mean {tot / max(1, len(rows)):.0f} generated tokens/puzzle", flush=True)


if __name__ == "__main__":
    main()
