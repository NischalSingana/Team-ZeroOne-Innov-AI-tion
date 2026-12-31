"""Reinforcement learning (GRPO, TRL library) for the LoRA adapter on puzzles with checkable answers. One 80 GB GPU.

python train_rl.py --model weights/base --init runs/stage1/adapter --pool data/pool_rl.jsonl.gz --eval data/eval_sets.jsonl --out runs/rl --steps 520 --minutes 245 --gen-batch 512 --eval-every 40
Reward 1 if the finished attempt's ANSWER line equals the known answer (official normaliser), else 0. With --short 0.1 a right
answer of 400 tokens earns 0.96, so that shorter solutions win where all attempts are right (use --scale batch with it).
"""
import argparse
import collections
import glob
import gzip
import json
import os
import random
import time

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from evaluate import extract_answer, normalize_answer

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
rd = lambda p: [json.loads(l) for l in (gzip.open(p, "rt") if p.endswith("gz") else open(p)) if l.strip()]


def right(text, answer, kind):
    try:
        p = normalize_answer(extract_answer(text), kind)
    except IndexError:                               # nothing after the last "ANSWER:"
        return 0.0
    return float(p != "" and p == normalize_answer(answer, kind))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600, help="optimizer steps")
    ap.add_argument("--minutes", type=float, default=0, help="stop and save after this time")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--micro", type=int, default=32, help="attempts per micro-batch")
    ap.add_argument("--per-step", type=int, default=512, help="attempts per optimizer step")
    ap.add_argument("--gen-batch", type=int, default=1024, help="attempts per generation round")
    ap.add_argument("--n", type=int, default=8, help="attempts per puzzle")
    ap.add_argument("--max-new", type=int, default=1000)
    ap.add_argument("--loss", default="dapo")
    ap.add_argument("--scale", default="group", help="divide rewards by the spread of the group or of the whole batch")
    ap.add_argument("--short", type=float, default=0.0, help="reward taken off a right answer per 1,000 tokens: makes solutions shorter where the model is already safe")
    ap.add_argument("--no-gc", action="store_true", help="no gradient checkpointing (faster, needs more memory)")
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--stop-drop", type=float, default=0.0, help="stop when the objective on the evaluation puzzles falls this far below its value at the start")
    ap.add_argument("--eval-n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    tmpl = lambda q: tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    rows = rd(a.pool)
    random.Random(a.seed).shuffle(rows)
    ds = Dataset.from_list([dict(prompt=tmpl(r["question"]), answer=str(r["answer"]), kind=r["answer_type"], source=r["source"]) for r in rows])
    ev = rd(a.eval)
    ep = [tmpl(r["question"]) for r in ev]
    print(f"[{time.time() - t0:.0f}s] {len(ds)} puzzles {collections.Counter(r['source'] for r in rows)}, {len(ev)} evaluation puzzles", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    if a.init:
        model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for m in model.modules():                        # let autocast handle LoRA inputs: no fp32 copies of activations
        if hasattr(m, "cast_input_dtype_enabled"):
            m.cast_input_dtype_enabled = False
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

    def correct(prompts, completions, completion_ids, answer, kind, source, log_metric=None, **kw):
        r = [right(c, x, k) if i[-1] in eos else 0.0 for c, i, x, k in zip(completions, completion_ids, answer, kind)]
        if log_metric:
            for s in sorted(set(source)):
                log_metric(f"acc_{s}", float(np.mean([v for v, z in zip(r, source) if z == s])))
            log_metric("unfinished", float(np.mean([i[-1] not in eos for i in completion_ids])))
            g = np.array(r).reshape(-1, a.n).mean(1)
            log_metric("useful_groups", float(((g > 0) & (g < 1)).mean()))
        return [v - a.short * len(i) / 1000 if v else 0.0 for v, i in zip(r, completion_ids)]
    cfg = GRPOConfig(output_dir=a.out, max_steps=a.steps, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=10, optim="adamw_torch_fused", weight_decay=0.0, max_grad_norm=1.0,
                     per_device_train_batch_size=a.micro, gradient_accumulation_steps=a.per_step // a.micro, steps_per_generation=a.gen_batch // a.micro, num_generations=a.n, max_completion_length=a.max_new,
                     temperature=1.0, top_p=1.0, loss_type=a.loss, scale_rewards=a.scale, beta=0.0, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem, vllm_max_model_length=1900,
                     vllm_importance_sampling_correction=False, bf16=True, gradient_checkpointing=not a.no_gc, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_steps=a.save_every, save_total_limit=3, report_to="none", seed=a.seed, disable_tqdm=True)

    first = []                                       # objective before training

    class Watch(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            k = {x: (round(v, 6) if isinstance(v, float) else v) for x, v in (logs or {}).items() if x in ("loss", "grad_norm", "learning_rate", "entropy", "completions/mean_length", "step_time") or x.startswith(("acc_", "unfinished", "useful", "clip_ratio/region_mean"))}
            with open(f"{a.out}/log.jsonl", "a") as f:
                f.write(json.dumps(dict(step=state.global_step, t=round(time.time() - t0), **k)) + "\n")
            if state.global_step <= 6 or state.global_step % 10 == 0:
                print(f"[{time.time() - t0:.0f}s] step {state.global_step}", json.dumps(k), flush=True)

        def on_step_end(self, args, state, control, **kw):
            if a.eval_every and state.global_step % a.eval_every == 0:
                now = evaluate(state.global_step)
                if a.stop_drop and first and now < first[0] - a.stop_drop:
                    print(f"objective {now:.3f} is far below {first[0]:.3f} at the start: stopping", flush=True)
                    control.should_training_stop = control.should_save = True
            if a.minutes and time.time() - t0 > a.minutes * 60:
                control.should_training_stop = control.should_save = True

    trainer = GRPOTrainer(model=model, reward_funcs=correct, args=cfg, train_dataset=ds, processing_class=tok, callbacks=[Watch()])

    def evaluate(step):
        from vllm import SamplingParams
        t = time.time()
        trainer.vllm_generation.sync_weights()
        outs = trainer.vllm_generation.llm.generate(ep, SamplingParams(n=a.eval_n, temperature=0.6, top_p=0.95, max_tokens=1024, seed=1), use_tqdm=False)
        by, tk = collections.defaultdict(lambda: collections.defaultdict(list)), []
        for r, o in zip(ev, outs):
            by[r["set"]][r["family"]].append(np.mean([right(c.text, r["answer"], r["answer_type"]) if c.finish_reason == "stop" else 0.0 for c in o.outputs]))
            tk += [len(c.token_ids) for c in o.outputs]
        s = {k: round(float(np.mean([np.mean(v) for v in f.values()])), 4) for k, f in sorted(by.items())}
        fam = {k: {x: round(float(np.mean(v)), 2) for x, v in sorted(f.items())} for k, f in sorted(by.items())}
        with open(f"{a.out}/evals.jsonl", "a") as f:
            f.write(json.dumps(dict(step=step, sets=s, families=fam, tokens=float(np.mean(tk)), t=round(time.time() - t0))) + "\n")
        un = [x for k in s if k.startswith("held") for x in fam[k].values()]
        obj = float(np.exp(.3 * np.log(max(s.get("seen", 1), .01)) + .3 * np.log(max(s.get("harder", 1), .01)) + .4 * np.log(max(np.mean(un) if un else 1, .01))))
        print(f"[{time.time() - t0:.0f}s] EVAL step {step} objective {obj:.3f} {s} mean tokens {np.mean(tk):.0f} ({time.time() - t:.0f}s)", flush=True)
        return obj

    os.makedirs(a.out, exist_ok=True)
    ck = sorted(glob.glob(f"{a.out}/checkpoint-*"), key=lambda p: int(p.split("-")[-1]))
    if not ck:
        first.append(evaluate(0))
    trainer.train(resume_from_checkpoint=ck[-1] if ck else None)
    evaluate(trainer.state.global_step)
    trainer.model.save_pretrained(f"{a.out}/adapter")
    json.dump(dict(args=vars(a), steps=trainer.state.global_step, seconds=round(time.time() - t0), gpu=torch.cuda.get_device_name(0)), open(f"{a.out}/summary.json", "w"), indent=1)
    print(f"[{time.time() - t0:.0f}s] saved {a.out}/adapter after {trainer.state.global_step} steps", flush=True)


if __name__ == "__main__":
    main()
