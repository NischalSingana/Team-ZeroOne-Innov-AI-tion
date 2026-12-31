"""Train the checker: a small LoRA adapter on top of the final weights that says whether a solution is right.

torchrun --nproc_per_node 2 train_check.py --model weights --data data/check_train.jsonl.gz --out runs/check

One label per solution: "yes" if the official normaliser accepted its answer, "no" otherwise. With --every, the model must
also predict that label, with a small weight, after each token of the solution. With --compare, the two solutions of a pair
(same puzzle, one right, one wrong) are also compared directly: the right one must get the higher score, which is what the
votes depend on. One or two free T4s are enough.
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

from checker import check_prompt, versus_prompt  # noqa: E402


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
    ap.add_argument("--init-adapter", help="continue from this checker")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--every", type=float, default=0.2, help="weight of the prediction after each token of the solution")
    ap.add_argument("--compare", type=float, default=0.0, help="weight of the comparison within a pair")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch-tokens", type=int, default=3000, help="padded tokens per micro-batch")
    ap.add_argument("--accum", type=int, default=8, help="micro-batches per step, over all GPUs")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=1700)
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--bf16", action="store_true", help="for GPUs newer than the T4")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import peft
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rank, world, cuda = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), torch.cuda.is_available()
    if world > 1:
        dist.init_process_group("nccl")
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    assert a.accum % world == 0
    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    yes, no = (tok(w, add_special_tokens=False)["input_ids"] for w in ("yes", "no"))
    assert len(yes) == len(no) == 1
    yes, no = yes[0], no[0]
    rows = [json.loads(l) for l in (gzip.open(a.data, "rt") if a.data.endswith("gz") else open(a.data)) if l.strip()]
    rows = rows[:a.max_examples] if a.max_examples else rows
    ex, units = [], {}                                               # (token ids, first and last token of the (second) solution, label, pair)
    for r in rows:
        if r.get("against"):                                         # two solutions side by side: is the first one right?
            s, sol, mark = versus_prompt(tok, r["question"], r["solution"], r["against"]), r["against"].strip(), "\n\nSOLUTION B\n"
        else:
            s, sol, mark = check_prompt(tok, r["question"], r["solution"]), r["solution"].strip(), "\n\nSOLUTION\n"
        c = s.rindex(mark) + len(mark)
        e = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        ids, off = e["input_ids"], e["offset_mapping"]
        if len(ids) <= a.max_len:
            inside = [i for i, (x, y) in enumerate(off) if x >= c and y <= c + len(sol)]
            pair = r.get("pair") if a.compare else None
            ex.append((ids, inside[0], inside[-1], r["right"], pair))
            units.setdefault(pair or f"single {len(ex)}", []).append(ex[-1])
    units = list(units.values())                                     # the two solutions of a pair stay in the same micro-batch
    random.shuffle(units)
    batches, W, longest = [], 512, lambda u: max(len(e[0]) for e in u)
    for w in range(0, len(units), W):
        cur = []
        for u in sorted(units[w:w + W], key=longest):
            if cur and longest(u) * (len(cur) + len(u)) > a.batch_tokens:
                batches.append(cur)
                cur = []
            cur = cur + u
        if cur:
            batches.append(cur)
    random.shuffle(batches)
    steps, ntok = len(batches) // a.accum, sum(len(e[0]) for e in ex)
    if rank == 0:
        print(f"{len(ex)}/{len(rows)} solutions, {sum(e[3] for e in ex) / len(ex):.0%} right, {ntok:,} tokens, {len(batches)} micro-batches, {steps} steps", flush=True)

    dt = torch.bfloat16 if a.bf16 or not cuda else torch.float16
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map={"": dev}, attn_implementation="sdpa")
    model.config.use_cache = False
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for m in model.modules():
        if hasattr(m, "cast_input_dtype_enabled"):
            m.cast_input_dtype_enabled = False
    par = [p for p in model.parameters() if p.requires_grad]
    for p in par:
        p.data = p.data.float()
    if world > 1:
        for p in par:
            dist.broadcast(p.data, 0)
    opt = torch.optim.AdamW(par, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    scaler = torch.amp.GradScaler(dev.type, init_scale=2.0 ** 12, enabled=dt == torch.float16)
    core = model.get_base_model()
    side = (core.lm_head.weight[yes].float() - core.lm_head.weight[no].float()).detach()

    def forward(b):
        n = max(len(e[0]) for e in b)
        ids, att, sol = torch.full((len(b), n), eos), torch.zeros((len(b), n), dtype=torch.long), torch.zeros((len(b), n), dtype=torch.bool)
        for i, (x, s, z, *_) in enumerate(b):
            ids[i, :len(x)], att[i, :len(x)], sol[i, s:z + 1] = torch.tensor(x), 1, True
        ids, att, sol = ids.to(dev), att.to(dev), sol.to(dev)
        y = torch.tensor([float(e[3]) for e in b], device=dev)
        with torch.autocast(dev.type, dtype=dt):
            h = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            last = core.lm_head(h[torch.arange(len(b), device=dev), att.sum(1) - 1])
        last = last.float()
        end = F.cross_entropy(last, torch.where(y > 0, yes, no), reduction="none")
        loss, ev = end.sum(), torch.zeros((), device=dev)
        if a.every:
            who = torch.arange(len(b), device=dev)[:, None].expand_as(sol)[sol]
            t = F.binary_cross_entropy_with_logits(h[sol].float() @ side, y[who], reduction="none")
            ev = (torch.zeros(len(b), device=dev).index_add(0, who, t) / sol.sum(1)).sum()
            loss = loss + a.every * ev
        d = last[:, yes] - last[:, no]
        where, order, n_pairs = {}, 0, 0
        for i, e in enumerate(b):
            where.setdefault(e[4], {})[e[3]] = i
        both = [(g[1], g[0]) for k, g in where.items() if k and len(g) == 2]
        if both:
            r, w = map(list, zip(*both))
            loss = loss + a.compare * F.softplus(d[w] - d[r]).sum()
            order, n_pairs = (d[r] > d[w]).sum().item(), len(both)
        return loss, torch.tensor([end.sum().item(), float(ev.detach()), ((d > 0) == (y > 0)).sum().item(), len(b), int(att.sum()), order, n_pairs], dtype=torch.float64, device=dev)

    def save():
        os.makedirs(f"{a.out}/adapter", exist_ok=True)
        save_file({k: v.detach().half().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}, f"{a.out}/adapter/adapter_model.safetensors", metadata={"format": "pt"})
        model.peft_config["default"].save_pretrained(f"{a.out}/adapter")

    log = open(f"{a.out}/logs/log_history.jsonl" if rank == 0 else os.devnull, "w")
    model.train()
    acc, seen, skipped, done = torch.zeros(7, dtype=torch.float64, device=dev), 0, 0, 0
    for k in range(steps):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(k)
        mb = batches[k * a.accum:(k + 1) * a.accum]
        n_ex = sum(map(len, mb))
        for b in mb[rank::world]:
            try:
                loss, s = forward(b)
                scaler.scale(loss / n_ex).backward()
                acc += s
            except torch.OutOfMemoryError:
                loss = None
                torch.cuda.empty_cache()
                skipped += 1
        for p in par:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if world > 1:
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
        done = k + 1
        if rank == 0 and a.save_every and done % a.save_every == 0:
            save()
        if done % 10 == 0 or done == steps:
            x = acc.clone()
            if world > 1:
                dist.all_reduce(x)
            acc.zero_()
            e, n = time.time() - t0, max(1, x[3].item())
            seen += x[4].item()
            r = dict(step=done, loss=round(x[0].item() / n, 4), loss_every_token=round(x[1].item() / n, 4), accuracy=round(x[2].item() / n, 4), pairs_in_order=round(x[5].item() / max(1, x[6].item()), 4), learning_rate=opt.param_groups[0]["lr"], grad_norm=round(float(gn), 3),
                     tokens=int(seen), tokens_per_s=round(seen / e), elapsed_s=round(e), skipped=skipped)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if rank == 0:
                print(f"step {done}/{steps}  loss {r['loss']:.4f}  judged correctly {r['accuracy']:.0%}  pairs in order {r['pairs_in_order']:.0%}  lr {r['learning_rate']:.1e}  {seen / 1e6:.2f} M tokens  {r['tokens_per_s']} tokens/s  {e / 60:.0f} min done, {e / done * (steps - done) / 60:.0f} min left" + (f"  skipped {skipped}" if skipped else ""), flush=True)
    if rank == 0:
        save()
        wall = time.time() - t0
        json.dump({"command": " ".join(sys.argv), "args": vars(a), "data": {"file": a.data, "sha256": sha(a.data), "solutions": len(ex), "tokens": ntok},
                   "optimizer": "AdamW(betas=(0.9,0.99), wd=0), grad clip 1.0, linear warmup + cosine to 10%", "precision": f"{dt} (LoRA weights fp32)",
                   "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}}, open(f"{a.out}/logs/train_config.json", "w"), indent=1)
        json.dump({"started_utc": started, "gpu": f"{world} x {torch.cuda.get_device_name(0) if cuda else 'cpu'}", "wall_seconds": round(wall), "gpu_hours": round(world * wall / 3600, 3), "global_steps": done,
                   "skipped_microbatches": skipped, "weight_sha256": {"adapter/adapter_model.safetensors": sha(f"{a.out}/adapter/adapter_model.safetensors")}}, open(f"{a.out}/logs/run_summary.json", "w"), indent=1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
