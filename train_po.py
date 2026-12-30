"""Preference training on the model's own attempts (iterative reasoning preference optimisation), LoRA, fp16, free T4s.

torchrun --nproc_per_node 2 train_po.py --model weights/base --data data/pairs_r1.jsonl.gz --out runs/r1
torchrun --nproc_per_node 2 train_po.py --model weights/base --init-adapter runs/r1/adapter --data data/pairs_r2.jsonl.gz --out runs/r2

Each line of --data is one puzzle: {"question", "good": {"text", "lp"}, "bad": {"text", "lp"} or null}. "lp" is the summed
log-probability of the attempt under the model that wrote it, so no second copy of the model is needed.
Loss = -log sigmoid(beta * ((good - good_ref) - (bad - bad_ref))) + alpha * mean token loss of the good attempt.
Lines without a bad attempt (puzzles the model always solves) only get the second term, which keeps those skills in place.
Writes <out>/adapter and <out>/logs/.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import random
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")   # identical in solve.py


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--no-bad", action="store_true", help="ignore wrong attempts: plain training on correct attempts (ablation)")
    ap.add_argument("--teacher", help="adapter of the practised model: match its next-token probabilities on the good attempts instead of only the sampled tokens")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch-tokens", type=int, default=2600, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=8, help="micro-batches per step, over all GPUs")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--max-len", type=int, default=1150)
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=0, help="safety stop")
    ap.add_argument("--bf16", action="store_true", help="for GPUs newer than the T4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=100)
    a = ap.parse_args()
    import peft
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    assert a.accum % world == 0
    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    rows = [json.loads(l) for l in (gzip.open(a.data, "rt") if a.data.endswith("gz") else open(a.data)) if l.strip()]
    if a.max_examples:
        rows = rows[:a.max_examples]
    P = tok.apply_chat_template([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}] for r in rows], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    P = tok(P, add_special_tokens=False)["input_ids"]
    G = tok([r["good"]["text"] for r in rows], add_special_tokens=False)["input_ids"]
    B = tok([(r.get("bad") or {"text": ""})["text"] for r in rows], add_special_tokens=False)["input_ids"]
    ex = []                                                          # (prompt, good, good ref, bad or None, bad ref)
    for r, p, g, b in zip(rows, P, G, B):
        bad = r.get("bad") if not a.no_bad else None
        b = b + ([eos] if bad and bad.get("fin", 1) else [])
        if len(p) + max(len(g) + 1, len(b)) <= a.max_len:
            ex.append((p, g + [eos], r["good"]["lp"], b if bad else None, bad["lp"] if bad else 0.0))
    cost = lambda e: max(len(e[0]) + len(e[1]), len(e[0]) + len(e[3]) if e[3] else 0)
    random.shuffle(ex)
    batches, W = [], 512
    for w in range(0, len(ex), W):
        cur, n = [], 0
        for e in sorted(ex[w:w + W], key=cost):
            k = 2 if e[3] else 1
            if cur and cost(e) * (n + k) > a.batch_tokens:
                batches.append(cur)
                cur, n = [], 0
            cur.append(e)
            n += k
        if cur:
            batches.append(cur)
    random.shuffle(batches)
    steps = len(batches) // a.accum
    ntok = sum(len(e[0]) * (2 if e[3] else 1) + len(e[1]) + len(e[3] or []) for e in ex)
    if rank == 0:
        print(f"{len(ex)}/{len(rows)} puzzles, {sum(e[3] is not None for e in ex)} with a wrong attempt, {ntok:,} tokens, {len(batches)} micro-batches, {steps} steps", flush=True)

    dt = torch.bfloat16 if a.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map={"": torch.cuda.current_device()}, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if a.teacher:
        model.load_adapter(a.teacher, "teacher", is_trainable=False)
        model.set_adapter("default")
    for m in model.modules():                        # let autocast handle LoRA inputs: no fp32 copies of activations
        if hasattr(m, "cast_input_dtype_enabled"):
            m.cast_input_dtype_enabled = False
    par = [p for n, p in model.named_parameters() if p.requires_grad and ".teacher." not in n]
    for p in par:
        p.data = p.data.float()
    if world > 1:                                    # same start on every GPU
        for p in par:
            dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(par, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12, enabled=not a.bf16)
    core = model.get_base_model()

    C = 4096 if a.bf16 else 384

    def nll(h, y):                                   # chunked: full-vocabulary logits are never all in memory
        return F.cross_entropy(core.lm_head(h).float(), y, reduction="none")

    def soft(h, ht):                                 # cross-entropy against the teacher's distribution, minus its entropy (KL)
        s, t = F.log_softmax(core.lm_head(h).float(), -1), F.log_softmax(core.lm_head(ht).float(), -1)
        return (t.exp() * (t - s)).sum(-1)

    def forward(b):
        """Loss of one micro-batch and its statistics."""
        S = [(e[0], e[1]) for e in b] + [(e[0], e[3]) for e in b if e[3]]
        m = max(len(p) + len(s) for p, s in S)
        ids, att, lab = torch.full((len(S), m), eos), torch.zeros((len(S), m), dtype=torch.long), torch.full((len(S), m), -100)
        for i, (p, s) in enumerate(S):
            n = len(p) + len(s)
            ids[i, :n], att[i, :n], lab[i, len(p):n] = torch.tensor(p + s), 1, torch.tensor(s)
        ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
        y = lab[:, 1:]
        k = y != -100
        with torch.autocast("cuda", dtype=dt):
            if a.teacher:
                model.set_adapter("teacher")
                with torch.no_grad():
                    ht = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1][k]
                model.set_adapter("default")
            h = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            who = torch.arange(len(S), device="cuda")[:, None].expand_as(y)[k]
            hk, yk = h[k], y[k]
            t = torch.cat([checkpoint(nll, hk[i:i + C], yk[i:i + C], use_reentrant=False) for i in range(0, len(yk), C)])
            if a.teacher:
                q = torch.cat([checkpoint(soft, hk[i:i + C], ht[i:i + C], use_reentrant=False) for i in range(0, len(yk), C)])
        lp = -torch.zeros(len(S), device="cuda").index_add(0, who, t)
        n_good = torch.tensor([len(e[1]) for e in b], device="cuda", dtype=torch.float32)
        good = lp[:len(b)]
        if a.teacher:                                # only the first len(b) sequences are good attempts
            loss = (torch.zeros(len(S), device="cuda").index_add(0, who, q)[:len(b)] / n_good).sum()
        else:
            loss = a.alpha * (-good / n_good).sum()
        st = torch.zeros(6, device="cuda", dtype=torch.float64)
        st[0], st[1], st[5] = (-good / n_good).sum().item(), len(b), int(att.sum())
        pair = [i for i, e in enumerate(b) if e[3]]
        if pair:
            ref = torch.tensor([b[i][2] - b[i][4] for i in pair], device="cuda")
            z = a.beta * (good[pair] - lp[len(b):] - ref)
            loss = loss + F.softplus(-z).sum()
            st[2], st[3], st[4] = F.softplus(-z).sum().item(), (z > 0).sum().item(), len(pair)
        return loss, st
    log = open(f"{a.out}/logs/log_history.jsonl" if rank == 0 else os.devnull, "w")
    model.train()
    acc, allst, done, skipped, stop = torch.zeros(6, device="cuda", dtype=torch.float64), 0, 0, 0, False
    for st_ in range(steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(st_)
        mb = batches[st_ * a.accum:(st_ + 1) * a.accum]
        n_ex = sum(map(len, mb))
        for b in mb[rank::world]:
            try:
                loss, s = forward(b)
                scaler.scale(loss / n_ex).backward()
                acc += s
            except torch.cuda.OutOfMemoryError:
                loss = None
                torch.cuda.empty_cache()
                skipped += 1
        for p in par:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if world > 1:                                # sum the LoRA gradients of all GPUs
            flat = torch.cat([p.grad.view(-1) for p in par])
            dist.all_reduce(flat)
            o = 0
            for p in par:
                p.grad.copy_(flat[o:o + p.numel()].view_as(p))
                o += p.numel()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        done = st_ + 1
        if done % 10 == 0 or done == steps:
            e = time.time() - t0
            x = torch.cat([acc, torch.tensor([float(a.minutes and e > 60 * a.minutes)], device="cuda", dtype=torch.float64)])
            if world > 1:
                dist.all_reduce(x)
            acc.zero_()
            allst += x[5].item()
            stop = x[6].item() > 0
            r = dict(step=done, token_loss=round(x[0].item() / max(1, x[1].item()), 4), pair_loss=round(x[2].item() / max(1, x[4].item()), 4), pair_acc=round(x[3].item() / max(1, x[4].item()), 3),
                     learning_rate=opt.param_groups[0]["lr"], grad_norm=round(float(gn), 3), tokens=int(allst), tokens_per_s=round(allst / e), elapsed_s=round(e), eta_s=round(e / done * (steps - done)),
                     mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), skipped=skipped)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if rank == 0:
                print(f"step {done}/{steps}  loss {r['token_loss']:.4f}  " + (f"pairs right {r['pair_acc']:.0%}  " if x[4] else "") + f"lr {r['learning_rate']:.1e}  {allst / 1e6:.2f} M tokens  {r['tokens_per_s']} tokens/s  "
                      f"{e // 60:.0f} min done, {r['eta_s'] / 60:.0f} min left" + (f"  skipped {skipped}" if skipped else ""), flush=True)
        if rank == 0 and (done % a.save_every == 0 or done == steps or stop):
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file
            os.makedirs(f"{a.out}/adapter", exist_ok=True)
            save_file({k: v.detach().half().cpu().contiguous() for k, v in get_peft_model_state_dict(model, adapter_name="default").items()}, f"{a.out}/adapter/adapter_model.safetensors", metadata={"format": "pt"})
            model.peft_config["default"].save_pretrained(f"{a.out}/adapter")
        if stop:
            break
    if rank == 0:
        wall = time.time() - t0
        json.dump({"command": " ".join(sys.argv), "args": vars(a), "base_model": "Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                   "data": {"file": a.data, "sha256": sha(a.data), "puzzles": len(ex), "pairs": sum(e[3] is not None for e in ex), "tokens": ntok},
                   "optimizer": "AdamW(betas=(0.9,0.99), wd=0), grad clip 1.0, linear warmup + cosine to 10%", "precision": f"{dt} (LoRA weights fp32)",
                   "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}}, open(f"{a.out}/logs/train_config.json", "w"), indent=1)
        json.dump({"started_utc": started, "gpu": f"{world} x {torch.cuda.get_device_name(0)}", "wall_seconds": round(wall), "gpu_hours": round(world * wall / 3600, 3), "global_steps": done, "planned_steps": steps,
                   "stopped_early": done < steps, "skipped_microbatches": skipped, "weight_sha256": {"adapter/adapter_model.safetensors": sha(f"{a.out}/adapter/adapter_model.safetensors")}}, open(f"{a.out}/logs/run_summary.json", "w"), indent=1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
