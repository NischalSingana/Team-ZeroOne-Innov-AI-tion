"""Average several LoRA adapters of the same base model into one set of merged weights (a "model soup").

python soup.py --base weights/base --adapters runs/a/adapter runs/b/adapter --shares 0.5 0.5 --out weights
"""
import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def deltas(adapter):
    """module name -> (A, B, scale)"""
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    t = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    name = lambda k, x: k.replace("base_model.model.", "").replace(f".lora_{x}.weight", ".weight")
    A = {name(k, "A"): v for k, v in t.items() if ".lora_A." in k}
    B = {name(k, "B"): v for k, v in t.items() if ".lora_B." in k}
    assert set(A) == set(B)
    return {k: (A[k], B[k], cfg["lora_alpha"] / cfg["r"]) for k in A}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--shares", nargs="+", type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    shares = a.shares or [1 / len(a.adapters)] * len(a.adapters)
    assert len(shares) == len(a.adapters)
    D = [deltas(x) for x in a.adapters]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    for p in glob.glob(os.path.join(a.base, "*")):
        if os.path.isfile(p) and not p.endswith((".safetensors", ".bin", ".pt")):
            shutil.copy(p, a.out)
    n = 0
    for p in sorted(glob.glob(os.path.join(a.base, "*.safetensors"))):
        out = {}
        with safe_open(p, "pt") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if any(k in d for d in D):
                    x = w.to(dev, torch.float32)
                    for d, s in zip(D, shares):
                        if k in d:
                            A, B, c = d[k]
                            x += s * c * (B.to(dev, torch.float32) @ A.to(dev, torch.float32))
                    w, n = x.to(w.dtype).cpu(), n + 1
                out[k] = w.contiguous()
        save_file(out, os.path.join(a.out, os.path.basename(p)), metadata={"format": "pt"})
    assert n == len(set().union(*D))
    print(f"averaged {len(D)} adapters over {n} modules into {a.out}")


if __name__ == "__main__":
    main()
