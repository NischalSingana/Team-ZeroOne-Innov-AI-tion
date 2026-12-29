"""LoRA fine-tuning on the puzzle mixture; fits one free T4 (16 GB, fp16).

python train_sft.py --model weights/base --train data/train_mix.jsonl.gz --out runs/main
torchrun --nproc_per_node 2 train_sft.py ...        # both GPUs of a Kaggle T4 x2 session

Differences from the starter-kit baseline: token-budget batches of similar length, logits computed only on solution
tokens, no gradient checkpointing, source filters for ablations, and a time budget. The schedule is a function of the
planned number of steps (fixed by --max-examples), so a run is reproducible from its config.
Writes <out>/adapter and the required <out>/logs/.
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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on a 16 GB GPU

import peft
import torch
import torch.distributed as dist
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", help="continue from this adapter")
    ap.add_argument("--sources", default="seen,harder,novel")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0, help="token budget: keep the first examples up to this many tokens (for matched ablations)")
    ap.add_argument("--plan-steps", type=int, default=0, help="use the learning-rate schedule of a run with this many steps (ablations)")
    ap.add_argument("--stop-step", type=int, default=0, help="stop after this many steps (ablations)")
    ap.add_argument("--save-every", type=int, default=0, help="write a copy of the adapter to <out>/ckpt every N steps")
    ap.add_argument("--skip", type=int, default=0, help="skip this many examples (already used by an earlier stage)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--batch-tokens", type=int, default=3000, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=0, help="safety stop; the schedule itself never depends on time")
    a = ap.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    assert a.accum % world == 0
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in (gzip.open(a.train, "rt") if a.train.endswith(".gz") else open(a.train))]
    src = set(a.sources.split(","))
    rows = [r for r in rows if r.get("source", "seen") in src][a.skip:]
    if a.max_examples:
        rows = rows[:a.max_examples]

    P = tok.apply_chat_template([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}] for r in rows],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(P, add_special_tokens=False)["input_ids"]
    s_ids = tok([r["solution"] + tok.eos_token for r in rows], add_special_tokens=False)["input_ids"]
    ex = [(p, s) for p, s in zip(p_ids, s_ids) if len(p) + len(s) <= a.max_len and len(s) <= 1000]
    if a.max_tokens:
        c, k = 0, 0
        while k < len(ex) and c < a.max_tokens:
            c += len(ex[k][0]) + len(ex[k][1])
            k += 1
        ex = ex[:k]
    # batches: shuffle, sort inside large windows, cut by padded-token budget, shuffle batches
    batches, W = [], 512
    for _ in range(a.epochs):
        random.shuffle(ex)
        epoch = []
        for w in range(0, len(ex), W):
            cur = []
            for e in sorted(ex[w:w + W], key=lambda e: len(e[0]) + len(e[1])):
                m = len(e[0]) + len(e[1])
                if cur and m * (len(cur) + 1) > a.batch_tokens:
                    epoch.append(cur)
                    cur = []
                cur.append(e)
            if cur:
                epoch.append(cur)
        random.shuffle(epoch)
        batches += epoch
    ntok = sum(len(p) + len(s) for p, s in ex)
    steps = len(batches) // a.accum
    print(f"{len(ex)}/{len(rows)} examples, {ntok:,} tokens, {len(batches)} micro-batches, {steps} steps", flush=True)

    dt = torch.bfloat16 if a.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map={"": torch.cuda.current_device()}, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for m in model.modules():                        # let autocast handle LoRA inputs: no fp32 copies of activations
        if hasattr(m, "cast_input_dtype_enabled"):
            m.cast_input_dtype_enabled = False
    par = [p for p in model.parameters() if p.requires_grad]
    for p in par:
        p.data = p.data.float()
    opt = torch.optim.AdamW(par, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.plan_steps or steps)))))
    scaler = torch.amp.GradScaler("cuda", enabled=not a.bf16, init_scale=2.0 ** 12)
    core = model.get_base_model()

    def ce(h, y):                                    # chunked, so full-vocabulary logits are never all in memory
        return torch.nn.functional.cross_entropy(core.lm_head(h).float(), y, reduction="sum")
    log = open(f"{a.out}/logs/log_history.jsonl" if rank == 0 else os.devnull, "w")
    model.train()
    seen_tok, run_l, run_n, done, stopped = 0, 0.0, 0, 0, False
    for st in range(min(steps, a.stop_step or steps)):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(st)
        mb = batches[st * a.accum:(st + 1) * a.accum]
        n_lab = sum(len(s) for b in mb for _, s in b)
        for b in mb[rank::world]:
            m = max(len(p) + len(s) for p, s in b)
            ids = torch.full((len(b), m), tok.pad_token_id)
            lab = torch.full((len(b), m), -100)
            att = torch.zeros((len(b), m), dtype=torch.long)
            for i, (p, s) in enumerate(b):
                n = len(p) + len(s)
                ids[i, :n] = torch.tensor(p + s)
                lab[i, len(p):n] = torch.tensor(s)
                att[i, :n] = 1
            ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
            with torch.autocast("cuda", dtype=dt):
                h = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
                y = lab[:, 1:]
                k = y != -100
                hk, yk = h[k], y[k]
                loss = sum(checkpoint(ce, hk[i:i + 384], yk[i:i + 384], use_reentrant=False) for i in range(0, len(yk), 384)) / n_lab
            scaler.scale(loss).backward()
            run_l += loss.item() * n_lab
            seen_tok += int(att.sum())
        run_n += n_lab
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
        done = st + 1
        if a.save_every and rank == 0 and done % a.save_every == 0:
            from peft import get_peft_model_state_dict
            from safetensors.torch import save_file
            os.makedirs(f"{a.out}/ckpt", exist_ok=True)
            save_file({k: v.detach().half().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}, f"{a.out}/ckpt/adapter_model.safetensors")
            model.peft_config["default"].save_pretrained(f"{a.out}/ckpt")
        if done % 10 == 0 or done == steps:
            e = time.time() - t0
            tot = torch.tensor([run_l, seen_tok, float(a.max_minutes and e > 60 * a.max_minutes)], dtype=torch.float64, device="cuda")
            if world > 1:
                dist.all_reduce(tot)
            run_l, all_tok, stopped = tot[0].item(), int(tot[1]), tot[2].item() > 0
            r = dict(step=done, loss=round(run_l / run_n, 5), learning_rate=opt.param_groups[0]["lr"], grad_norm=round(float(gn), 4), tokens=all_tok,
                     tokens_per_s=round(all_tok / e), elapsed_s=round(e), eta_s=round(e / done * (steps - done)), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
            run_l, run_n = 0.0, 0
            log.write(json.dumps(r) + "\n")
            log.flush()
            if rank == 0:
                print(r, flush=True)
            if stopped:
                break
    if rank:
        dist.barrier()
        dist.destroy_process_group()
        return
    for p in par:
        p.data = p.data.half()
    model.save_pretrained(f"{a.out}/adapter")
    wall = time.time() - t0
    json.dump({"command": " ".join(sys.argv), "args": vars(a), "base_model": "Qwen/Qwen3-1.7B @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "data": {"file": a.train, "sha256": sha(a.train), "examples": len(ex), "tokens": ntok},
               "optimizer": "AdamW(betas=(0.9,0.99), wd=0.01), grad clip 1.0, linear warmup + cosine to 5%", "precision": str(dt),
               "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}},
              open(f"{a.out}/logs/train_config.json", "w"), indent=1)
    json.dump({"started_utc": started, "gpu": f"{world} x {torch.cuda.get_device_name(0)}", "wall_seconds": round(wall), "gpu_hours": round(world * wall / 3600, 3), "global_steps": done, "planned_steps": steps, "stopped_early": stopped,
               "weight_sha256": {"adapter/adapter_model.safetensors": sha(f"{a.out}/adapter/adapter_model.safetensors")}}, open(f"{a.out}/logs/run_summary.json", "w"), indent=1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    print("SAVED", f"{a.out}/adapter", round(wall), "s", flush=True)


if __name__ == "__main__":
    main()
