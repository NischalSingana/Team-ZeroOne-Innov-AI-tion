"""Merge a LoRA adapter into the base model: W <- W + (alpha / r) B A, written as a normal model folder.

python merge_lora.py --base weights/base --adapter runs/final/adapter --out weights
"""
import argparse
import glob
import json
import os
import shutil


def merge(base, adapter, out):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = lambda k, x: k.replace("base_model.model.", "").replace(f".lora_{x}.weight", ".weight")
    A = {name(k, "A"): v for k, v in lora.items() if ".lora_A." in k}
    B = {name(k, "B"): v for k, v in lora.items() if ".lora_B." in k}
    os.makedirs(out, exist_ok=True)
    for p in glob.glob(os.path.join(base, "*")):
        if os.path.isfile(p) and not p.endswith((".safetensors", ".bin", ".pt")):
            shutil.copy(p, out)
    used = 0
    for p in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
        t = {}
        with safe_open(p, "pt") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if k in A:
                    w = (w.to(dev, torch.float32) + scale * (B[k].to(dev, torch.float32) @ A[k].to(dev, torch.float32))).to(w.dtype).cpu()
                    used += 1
                t[k] = w.contiguous()
        save_file(t, os.path.join(out, os.path.basename(p)), metadata={"format": "pt"})
    assert used == len(A) == len(B) and used > 0, f"merged {used} of {len(A)} LoRA modules"
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"merged {used} LoRA modules into {out}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    merge(a.base, a.adapter, a.out)
