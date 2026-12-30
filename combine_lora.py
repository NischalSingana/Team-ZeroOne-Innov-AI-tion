"""Add LoRA adapters trained from the same base model: W + s1 * B1 A1 + s2 * B2 A2, written as one adapter of rank r1 + r2.

python combine_lora.py --out runs/both/adapter runs/methods/adapter:1.0 runs/pairs/adapter:1.0
"""
import argparse
import json
import os

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters", nargs="+", help="folder or folder:weight")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts, cfg, rank = [], None, 0
    for x in a.adapters:
        d, w = x.rsplit(":", 1) if ":" in x else (x, 1.0)
        c = json.load(open(f"{d}/adapter_config.json"))
        parts.append((load_file(f"{d}/adapter_model.safetensors"), float(w) * c["lora_alpha"] / c["r"]))
        rank, cfg = rank + c["r"], cfg or c
    assert all(p[0].keys() == parts[0][0].keys() for p in parts)
    out = {}
    for k in parts[0][0]:
        if ".lora_A." in k:
            out[k] = np.concatenate([p[k] for p, _ in parts], 0)
        else:
            out[k] = np.concatenate([(p[k].astype(np.float32) * s).astype(p[k].dtype) for p, s in parts], 1)
    cfg.update(r=rank, lora_alpha=rank)
    os.makedirs(a.out, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, f"{a.out}/adapter_model.safetensors", metadata={"format": "pt"})
    json.dump(cfg, open(f"{a.out}/adapter_config.json", "w"), indent=1)
    print("rank", rank, "parameters", sum(v.size for v in out.values()))


if __name__ == "__main__":
    main()
