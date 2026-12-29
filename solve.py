"""Inference: two-voice self-consistency with one <= 2.0B model.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/base     Qwen3-1.7B; if there is no base/ folder, the base model files are expected directly in weights/
                 (the layout of our Hugging Face repository)
weights/adapter  our LoRA adapter

Both voices share the same base weights in memory: the "tuned" voice answers with the LoRA adapter switched on, the
"base" voice with it switched off. Round 1 samples a few short solutions from each. If the ANSWER lines agree, the
puzzle is finished; otherwise both voices draw more samples and the majority ANSWER wins. The code never inspects the
puzzle text: it only passes it to the model and compares the model's own ANSWER lines. Runs offline. Falls back to
transformers + peft if vLLM is unavailable.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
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
    """Weight files directly inside d (the adapter folder is listed separately)."""
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.endswith((".safetensors", ".bin", ".pt", ".gguf")))


def count_params(model_dir):
    """Unique parameters from the safetensors headers (a stored copy of tied embeddings is counted once)."""
    from safetensors import safe_open
    cfg = os.path.join(model_dir, "config.json")
    tied = os.path.exists(cfg) and json.load(open(cfg)).get("tie_word_embeddings", False)
    n = 0
    for p in weight_files(model_dir):
        with safe_open(p, "pt") as f:
            for k in f.keys():
                if tied and k.startswith("lm_head"):
                    continue
                c = 1
                for d in f.get_slice(k).get_shape():
                    c *= d
                n += c
    return n


class VLLM:
    def __init__(self, base, adapter):
        import torch
        from vllm import LLM
        cap = torch.cuda.get_device_capability()[0]
        kw = dict(enable_lora=True, max_loras=1, max_lora_rank=json.load(open(os.path.join(adapter, "adapter_config.json")))["r"]) if adapter else {}
        self.llm = LLM(model=base, dtype="bfloat16" if cap >= 8 else "float16", max_model_len=4096, gpu_memory_utilization=0.88,
                       max_num_seqs=256, enable_prefix_caching=True, seed=0, disable_log_stats=True, **kw)
        self.adapter, self.name = adapter, "vllm"

    def __call__(self, prompts, n, temp, seed, tuned):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        sp = SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=MAX_NEW_TOKENS, seed=seed)
        lora = LoRARequest("tuned", 1, os.path.abspath(self.adapter)) if tuned and self.adapter else None
        out = self.llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
        return [[(o.text, len(o.token_ids)) for o in r.outputs] for r in out]


class HF:
    def __init__(self, base, adapter):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map={"": 0}).eval()
        if adapter:
            from peft import PeftModel
            self.m = PeftModel.from_pretrained(self.m, adapter).eval()
        self.adapter, self.name = adapter, "transformers"

    def __call__(self, prompts, n, temp, seed, tuned):
        import contextlib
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
                with torch.no_grad(), (self.m.disable_adapter() if self.adapter and not tuned else contextlib.nullcontext()):
                    g = self.m.generate(**e, max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=n, pad_token_id=self.tok.pad_token_id, **kw)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            g = g[:, e["input_ids"].shape[1]:]
            for j, i in enumerate(ix):
                res[i] = [(self.tok.decode(x, skip_special_tokens=True), int((x != self.tok.pad_token_id).sum())) for x in g[j * n:(j + 1) * n]]
            b += len(ix)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--r1", default="5,0", help="round 1: samples from the tuned voice, samples from the base voice")
    ap.add_argument("--r2", default="0,8", help="round 2 (only where round 1 disagrees): extra samples per voice")
    ap.add_argument("--agree", type=float, default=0.8, help="share of round-1 votes needed to stop early")
    ap.add_argument("--base-weight", type=float, default=1.0, help="weight of one base-voice vote (a tuned vote counts 1)")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--time-limit", type=float, default=95 * 60, help="no new batch starts after this many seconds")
    ap.add_argument("--hf", action="store_true", help="use transformers instead of vLLM")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.makedirs(a.output_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8-sig") if l.strip()]
    base, adapter = os.path.join(a.weights_dir, "base"), os.path.join(a.weights_dir, "adapter")
    if not os.path.isdir(base):
        base = a.weights_dir
    if not os.path.isdir(adapter):
        adapter = None
    r1, r2 = [tuple(map(int, x.split(","))) for x in (a.r1, a.r2)]
    if adapter is None:                          # base model only: all samples come from the one voice
        r1, r2 = (0, sum(r1)), (0, sum(r2))
    hashes = {os.path.relpath(p, a.weights_dir): sha256(p) for d in (base, adapter) if d for p in weight_files(d)}
    n_base, n_lora = count_params(base), count_params(adapter) if adapter else 0
    assert n_base + n_lora <= 2_000_000_000, (n_base, n_lora)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    engine = None
    if not a.hf:
        try:
            engine = VLLM(base, adapter)
        except Exception as e:  # noqa: BLE001
            print("vLLM unavailable, using transformers:", repr(e)[:300])
    engine = engine or HF(base, adapter)
    slow = engine.name == "transformers"
    print(f"[{time.time() - T0:.0f}s] {engine.name} ready, {len(rows)} puzzles, {n_base:,} + {n_lora:,} parameters", flush=True)

    gens = defaultdict(list)                     # puzzle index -> [(text, tokens, vote weight, voice)]
    late = lambda: time.time() - T0 > a.time_limit

    def run(idx, ns, seed, chunk):
        for b in range(0, len(idx), chunk):
            ix = idx[b:b + chunk]
            for tuned, n in ((True, ns[0]), (False, ns[1])):
                if n and late():
                    return print("time limit reached", flush=True)
                if n:
                    for i, outs in zip(ix, engine([prompts[i] for i in ix], n, a.temp, seed + b + tuned, tuned)):
                        gens[i] += [(t, k, 1.0 if tuned else a.base_weight, "tuned" if tuned else "base") for t, k in outs]
            print(f"[{time.time() - T0:.0f}s] {b + len(ix)}/{len(idx)} (samples {ns[0]}+{ns[1]})", flush=True)

    def vote(i):
        """(winning key, its share of all vote weight)"""
        c, tot = Counter(), 0.0
        for t, _, w, _ in gens[i]:
            tot += w
            k = key(extract_answer(t))
            if k:
                c[k] += w
        return (c.most_common(1)[0][0], c.most_common(1)[0][1] / tot) if c else ("", 0.0)

    every, chunk = list(range(len(rows))), 64 if slow else 256
    if slow:                                     # one tuned sample for everyone first, so every puzzle gets an answer
        run(every, (1, 0) if adapter else (0, 1), 1, chunk)
    run(every, r1, 1000, chunk)
    todo = [i for i in every if vote(i)[1] < a.agree - 1e-9] if sum(r2) else []
    print(f"[{time.time() - T0:.0f}s] {len(todo)} puzzles go to round 2", flush=True)
    run(todo, r2, 1000000, chunk)

    tot = 0
    with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="") as f, \
            open(os.path.join(a.output_dir, "generations.jsonl"), "w") as g:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for i, r in enumerate(rows):
            k = vote(i)[0]
            w.writerow([r["id"], next((x for x in (extract_answer(t) for t, *_ in gens[i]) if x and key(x) == k), "")])
            for s, (t, n, _, voice) in enumerate(gens[i]):
                tot += n
                g.write(json.dumps({"id": r["id"], "sample": s, "n_tokens": min(n, MAX_NEW_TOKENS), "text": t, "voice": voice}, ensure_ascii=False) + "\n")
    import torch
    import transformers
    info = {"n_params": n_base + n_lora, "n_params_base": n_base, "n_params_adapter": n_lora, "base_model": "Qwen/Qwen3-1.7B", "weight_sha256": hashes,
            "engine": engine.name, "n_puzzles": len(rows), "n_answered": sum(bool(v) for v in gens.values()), "n_round2": len(todo),
            "mean_generated_tokens": tot / max(1, len(rows)), "sampling": {"r1": r1, "r2": r2, "agree": a.agree, "base_weight": a.base_weight, "temp": a.temp},
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), "wall_seconds": round(time.time() - T0, 1)}
    json.dump(info, open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    print(f"done in {time.time() - T0:.0f}s, mean {tot / max(1, len(rows)):.0f} generated tokens/puzzle", flush=True)


if __name__ == "__main__":
    main()
