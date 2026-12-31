"""Inference: one fine-tuned Qwen3-1.7B solves every puzzle several times, checks its own solutions, and votes.

    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

weights/ is a normal Hugging Face model folder (our merged weights, the first solver). Two small LoRA adapters for the same
model give it two more roles; it plays one role at a time, and the roles are changed in place, in a few seconds:
  weights/second   the second solver. It was trained one step further, on pairs of a right and a wrong solution, and makes
                   other mistakes than the first one, so votes from both are worth more than twice as many from one.
  weights/checker  the checker. It reads each finished solution and answers one question with yes or no: is the final answer
                   right? How sure it is becomes the weight of that solution's vote.
Without these folders the first solver works alone and every solution counts one vote.

The puzzles are solved in rounds. A puzzle is finished as soon as its best ANSWER is far enough ahead of the second one; the
others get more solutions, as long as there is time. The code never inspects the puzzle text: it only passes it to the model
and compares the model's own ANSWER lines. Runs offline. If vLLM cannot be used, plain transformers takes over (without the
checker). For reproduction, the folder may hold weights/base and weights/adapter instead of merged weights.
"""
import argparse
import csv
import functools
import glob
import hashlib
import json
import math
import os
import platform
import re
import shutil
import tempfile
import time
from collections import defaultdict

T0 = time.time()
MAX_NEW_TOKENS = 1024
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
FINISH = "Your space is used up. Give your best final answer now, in one line of the form 'ANSWER: <answer>'."
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    """Text after the LAST 'ANSWER:' (same rule as evaluate.py); of a multiple-choice answer only the letter is kept."""
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m and m[-1].strip() else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return option_letter(ans)[:64]


def option_letter(ans):
    """'(C)', '(C) 50', '**(C)** 50' or 'C. 50' -> 'C'. The model likes to repeat the whole option where only its letter is wanted."""
    s = re.sub(r"[*_`]", "", ans).strip(" \"'")
    m = re.fullmatch(r"\(?([A-Za-z])\)(?:[\s:.,-].*)?", s) or re.fullmatch(r"([A-H])[.:]\s+\S.*", s)
    return m.group(1).upper() if m else ans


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
    cfg = os.path.join(d, "config.json")         # an adapter folder has none
    tied = os.path.exists(cfg) and json.load(open(cfg)).get("tie_word_embeddings", False)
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


def wear(model, folder):
    """Runs inside vLLM, on its copy of the model. With a folder: add the change of that LoRA adapter to the weights
    (W + alpha / r * B A). Without: put the original weights back, bit for bit, from a copy in main memory.
    vLLM's own LoRA mode gives the same answers but made every solution several times slower on a T4."""
    import torch
    from safetensors.torch import load_file
    P = dict(model.named_parameters())
    kept = model.__dict__.setdefault("solver_weights", {})
    if not folder:
        for n, w in kept.items():
            P[n].data.copy_(w)
        return len(kept)
    cfg = json.load(open(os.path.join(folder, "adapter_config.json")))
    t = load_file(os.path.join(folder, "adapter_model.safetensors"))
    parts = defaultdict(list)                    # vLLM keeps q, k, v in one matrix, and gate, up in another
    for k in t:
        if ".lora_A." in k:
            where, leaf = k.replace("base_model.model.", "").replace(".lora_A.weight", "").rsplit(".", 1)
            joint = {"q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj", "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}.get(leaf, leaf)
            parts[f"{where}.{joint}.weight"].append((("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj").index(leaf) if joint != leaf else 0, k))
    for n in kept.keys() - parts.keys():
        P[n].data.copy_(kept[n])
    for n, ks in parts.items():
        w = P[n].data
        if n not in kept:
            kept[n] = w.cpu().clone()
        up = lambda k: t[k].to(w.device, torch.float32)
        change = torch.cat([up(k.replace(".lora_A.", ".lora_B.")) @ up(k) for _, k in sorted(ks)]) * (cfg["lora_alpha"] / cfg["r"])
        assert change.shape == w.shape, (n, change.shape, w.shape)
        w.copy_((kept[n].to(w.device).float() + change).to(w.dtype))
    return len(parts)


class VLLM:
    name = "vllm"

    def __init__(self, path, checker=None):
        # The optional FlashInfer sampler compiles code at start-up and needs a CUDA compiler; the built-in one does not.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")   # lets us send the function `wear` to vLLM's own process
        import torch
        from vllm import LLM
        cap = torch.cuda.get_device_capability()[0]
        self.llm = LLM(model=path, dtype="bfloat16" if cap >= 8 else "float16", max_model_len=4096, gpu_memory_utilization=0.88,
                       max_num_seqs=256, enable_prefix_caching=True, seed=0, disable_log_stats=True)
        self.checker = checker and os.path.abspath(checker)
        self.worn = None                         # the adapter that is on at the moment
        t = self.llm.get_tokenizer()
        self.yes, self.no = (t.encode(w, add_special_tokens=False)[0] for w in ("yes", "no"))

    def __call__(self, prompts, n, temp, seed, adapter=None):
        from vllm import SamplingParams
        self.wear(adapter)
        sp = SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=MAX_NEW_TOKENS, seed=seed, logprobs=None if self.checker else 0)
        return [[(o.text, len(o.token_ids), (o.cumulative_logprob or 0.0) / max(1, len(o.token_ids))) for o in r.outputs]
                for r in self.llm.generate(prompts, sp, use_tqdm=False)]

    def wear(self, folder):
        folder = folder and os.path.abspath(folder)
        if folder != self.worn:
            self.worn = "unknown"                # stays so if the change fails half-way: the next call then sets every weight again
            self.llm.apply_model(functools.partial(wear, folder=folder))
            self.llm.reset_prefix_cache()        # what was computed with the other weights must not be used again
            self.worn = folder

    def check(self, prompts, late):
        """For each question to the checker: log-odds of the model, with the checker on, answering yes. One token each."""
        from vllm import SamplingParams
        res = []
        self.wear(self.checker)
        for b in range(0, len(prompts), 1024):
            if late():
                break
            for r in self.llm.generate(prompts[b:b + 1024], SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), use_tqdm=False):
                lp = r.outputs[0].logprobs[0]
                y, n = (lp[t].logprob if t in lp else -20.0 for t in (self.yes, self.no))
                res.append(y - n)
        return res


class HF:
    name = "transformers"

    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map={"": 0}).eval()

    def __call__(self, prompts, n, temp, seed, adapter=None):
        import torch                             # always the first solver; `adapter` is only for vLLM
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
    ap.add_argument("--rounds", help="solutions per puzzle in each round, first solver + second solver; round 2 and later only for undecided puzzles")
    ap.add_argument("--lead", type=float, help="a puzzle is finished when its best answer is this far ahead of the second one")
    ap.add_argument("--trust", type=float, default=3.0, help="with the checker, a solution counts exp(log-odds of yes) votes, but at most exp(trust)")
    ap.add_argument("--temp", default="0.6,0.9", help="sampling temperature; with commas: one per round, the last one repeats")
    ap.add_argument("--time-limit", type=float, default=100 * 60, help="no solutions are written after this many seconds; checking and saving the last ones takes a few minutes more")
    ap.add_argument("--no-checker", action="store_true", help="count every solution as one vote")
    ap.add_argument("--no-second", action="store_true", help="only the first solver")
    ap.add_argument("--hf", action="store_true", help="use transformers instead of vLLM")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.makedirs(a.output_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8-sig") if l.strip()]
    path, tmp = a.weights_dir, None
    checker, second = (os.path.join(path, x) if os.path.isdir(os.path.join(path, x)) and not off else None
                       for x, off in (("checker", a.no_checker), ("second", a.no_second)))
    hashes = {os.path.relpath(p, path): sha256(p) for d in (path, *(os.path.join(path, x) for x in ("base", "adapter", "second", "checker"))) for p in weight_files(d)}
    if os.path.isdir(os.path.join(path, "adapter")):
        from merge_lora import merge
        base = os.path.join(path, "base") if os.path.isdir(os.path.join(path, "base")) else path
        tmp = tempfile.mkdtemp(prefix="merged_")
        path = merge(base, os.path.join(path, "adapter"), tmp)
    n_params = count_params(path) + sum(count_params(x) for x in (second, checker) if x)
    assert n_params <= 2_000_000_000, n_params

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    engine = None
    if not a.hf:
        try:
            engine = VLLM(path, checker)
        except Exception as e:  # noqa: BLE001
            print("vLLM unavailable, using transformers:", repr(e)[:300], flush=True)
    engine = engine or HF(path)
    if engine.name != "vllm":
        second = checker = None                  # the roles are changed inside vLLM only
    print(f"[{time.time() - T0:.0f}s] {engine.name} ready, {len(rows)} puzzles, {n_params:,} parameters" + (", two solvers" if second else "") + (", with the checker" if checker else ""), flush=True)

    gens = defaultdict(list)                     # puzzle index -> [(text, tokens, mean log-probability per token, number of the solver)]
    odds = defaultdict(list)                     # puzzle index -> log-odds of the checker, in the same order (None = not checked)
    pace = [0, 0.0]                              # solutions written so far, and the seconds this took
    left = lambda extra=0: T0 + a.time_limit + extra - time.time()

    def run(idx, n, seed, temp, by_second=False, everyone=False):
        """n solutions for each puzzle in idx; everyone=True lowers n on a slow GPU so that no puzzle stays without an answer"""
        nonlocal engine, second
        b = 0
        while b < len(idx):
            fits = left() * pace[0] / pace[1] if pace[0] else 1e9      # solutions that can still be written, at the speed so far
            if everyone and fits < n * (len(idx) - b):
                n = max(1, int(fits / (len(idx) - b)))
                print(f"[{time.time() - T0:.0f}s] slow GPU: {n} solutions per puzzle from here on", flush=True)
            size = 1536 // n if engine.name == "vllm" else 64
            if not everyone:                     # the last batch is made small enough to end in time
                size = min(size, int(fits / n))
            if left() < 0 or size < min(64, len(idx) - b):
                return print("time limit reached", flush=True)
            ix, start = idx[b:b + size], time.time()
            out = None
            while out is None:
                adapter = second if by_second else None
                try:
                    out = engine([prompts[i] for i in ix], n, temp, seed + b, adapter)
                except Exception as e:  # noqa: BLE001
                    if engine.name != "vllm":
                        raise
                    print("second solver stopped, only the first one from here on:" if adapter else "vLLM stopped, using transformers:", repr(e)[:300], flush=True)
                    second = None
                    if not adapter:
                        engine, pace[:] = HF(path), (0, 0.0)
                    start = time.time()
            for i, o in zip(ix, out):
                gens[i] += [(*x, 2 if adapter else 1) for x in o]
            pace[0] += n * len(ix)
            pace[1] += time.time() - start
            b += len(ix)
            print(f"[{time.time() - T0:.0f}s] {b}/{len(idx)} puzzles x {n}" + (" by the second solver" if adapter else ""), flush=True)

    def review(ix):
        """The checker reads every new solution that ends with an answer."""
        nonlocal checker
        new = {i: range(len(odds[i]), len(gens[i])) for i in ix}
        ask = [(i, k) for i in ix for k in new[i] if key(extract_answer(gens[i][k][0]))]
        try:
            from checker import check_prompt
            got = engine.check([check_prompt(tok, rows[i]["question"], gens[i][k][0]) for i, k in ask], lambda: left(480) < 0) if ask else []
        except Exception as e:  # noqa: BLE001
            print("checker stopped, plain voting from here on:", repr(e)[:300], flush=True)
            checker, a.lead = None, min(a.lead, 4)
            return odds.clear()
        got, asked = dict(zip(ask, got)), set(ask)
        for i in ix:
            for k in new[i]:
                if (i, k) in asked and (i, k) not in got:
                    break                        # out of time: this solution and the ones after it do not vote
                odds[i].append(got.get((i, k)))
        print(f"[{time.time() - T0:.0f}s] {len(got)} solutions checked", flush=True)

    def votes(i):
        """answer -> (its votes, (score, sample number) of its best solution)"""
        d = odds[i] if any(x is not None for x in odds[i]) else [None] * len(gens[i])      # none checked: one vote each
        c = {}
        for j, ((t, _, lp, _), o) in enumerate(zip(gens[i], d)):
            k = key(extract_answer(t))
            if k:
                n, best = c.get(k, (0.0, (-1e9, 0)))
                c[k] = n + (1 if o is None else math.exp(min(o, a.trust))), max(best, (lp if o is None else o, j))
        return c

    def vote(i):
        """(winning answer, lead over the second one); between equal answers the better single solution decides"""
        c = votes(i)
        if not c:
            return "", 0
        k = max(c, key=c.get)
        return k, c[k][0] - max([v[0] for x, v in c.items() if x != k], default=0)

    a.rounds = a.rounds or ("2+1,1+1,1+2,2+2,2+2,2+2,2+2,2+2" if checker else "3+2,1+2,2+2,2+2,2+2")
    a.lead = a.lead or (20 if checker else 4)
    temps = [float(t) for t in a.temp.split(",")]
    todo, sizes, slow = list(range(len(rows))), [], engine.name != "vllm"
    if slow:                                     # one sample for everyone first, so every puzzle gets an answer
        run(todo, 1, 1, temps[0])
    for k, r in enumerate(a.rounds.split(",")):
        sizes.append(len(todo))
        n1, n2 = map(int, (r + "+0").split("+")[:2])
        for n, by_second in ((n1, False), (n2, True)) if second else ((n1 + n2, False),):
            if n:
                run(todo, n, 1_000_000 * (k + 1) + 500_000 * by_second, temps[min(k, len(temps) - 1)], by_second, everyone=k == 0 and not by_second and not slow)
        if checker:
            review(todo)
        lead = {i: vote(i)[1] for i in todo}
        todo = sorted((i for i in todo if lead[i] < a.lead), key=lead.get)      # the least certain first, in case time runs out
        print(f"[{time.time() - T0:.0f}s] after round {k + 1}: {len(todo)} puzzles undecided", flush=True)
        if left() < 0 or not todo:
            break

    # A few puzzles are left where every solution ran out of tokens: the model sees its own longest one again and gives the final line.
    empty = [i for i in range(len(rows)) if gens[i] and not vote(i)[0]]
    if empty and engine.name == "vllm" and left(600) > 0:
        P = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": rows[i]["question"]},
                                      {"role": "assistant", "content": max((x[0] for x in gens[i]), key=len)}, {"role": "user", "content": FINISH}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in empty]
        for i, o in zip(empty, engine(P, 3, temps[0], 9)):
            gens[i] += [(*x, 1) for x in o]
        print(f"[{time.time() - T0:.0f}s] {len(empty)} puzzles had no finished solution, {sum(bool(vote(i)[0]) for i in empty)} of them now have an answer", flush=True)

    tot = checks = 0
    with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="") as f, \
            open(os.path.join(a.output_dir, "generations.jsonl"), "w") as g:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for i, r in enumerate(rows):
            k = vote(i)[0]
            w.writerow([r["id"], next((x for x in (extract_answer(t[0]) for t in gens[i]) if x and key(x) == k), "")])
            for s, (t, n, _, who) in enumerate(gens[i]):
                tot += n
                g.write(json.dumps({"id": r["id"], "sample": s, "solver": who, "n_tokens": min(n, MAX_NEW_TOKENS), "text": t}, ensure_ascii=False) + "\n")
            for s, d in enumerate(odds[i]):
                if d is not None:                # the checker's one-token generations, with its log-odds
                    checks += 1
                    g.write(json.dumps({"id": r["id"], "sample": f"check {s}", "n_tokens": 1, "text": "yes" if d > 0 else "no", "log_odds": round(d, 3)}) + "\n")
    import torch
    import transformers
    info = {"n_params": n_params, "base_model": "Qwen/Qwen3-1.7B", "weight_sha256": hashes, "engine": engine.name, "n_puzzles": len(rows),
            "n_answered": sum(bool(v) for v in gens.values()), "puzzles_per_round": sizes, "mean_generated_tokens": (tot + checks) / max(1, len(rows)), "checked_solutions": checks,
            "solvers": 2 if second else 1,
            "sampling": {"rounds": a.rounds, "lead": a.lead, "temp": a.temp, "trust": a.trust if checker else None}, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(), "wall_seconds": round(time.time() - T0, 1)}
    json.dump(info, open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"done in {time.time() - T0:.0f}s, mean {tot / max(1, len(rows)):.0f} generated tokens/puzzle", flush=True)


if __name__ == "__main__":
    main()
