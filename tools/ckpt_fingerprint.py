#!/usr/bin/env python3
"""Fingerprint a merged OpenVLA-OFT checkpoint (per-tensor float64 sum and abs-sum) or compare it with a reference.

  ckpt_fingerprint.py make  <ckpt_dir> <out.json>
  ckpt_fingerprint.py check <ckpt_dir> <ref.json>   # exit 0 if every tensor matches within tolerance
"""
import json, sys
from pathlib import Path
from safetensors import safe_open

def fingerprint(d):
    idx = json.loads((Path(d) / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for shard in sorted(set(idx.values())):
        with safe_open(str(Path(d) / shard), "pt") as f:
            for k in f.keys():
                t = f.get_tensor(k).double()
                out[k] = [t.sum().item(), t.abs().sum().item(), t.numel()]
    return out

mode, d, ref = sys.argv[1:4]
fp = fingerprint(d)
if mode == "make":
    Path(ref).write_text(json.dumps(fp)); print(f"{len(fp)} tensors -> {ref}")
else:
    r = json.loads(Path(ref).read_text())
    missing = sorted(set(r) ^ set(fp))
    worst = max(abs(fp[k][1] - r[k][1]) / max(r[k][1], 1e-12) for k in r if k in fp)
    exact = sum(fp[k] == r[k] for k in r if k in fp)
    print(f"tensors {len(fp)}/{len(r)}  bit-identical sums {exact}  worst relative abs-sum diff {worst:.2e}  missing {len(missing)}")
    ok = not missing and worst < 1e-3
    print("MATCH" if ok else "MISMATCH: do not start training, message the first author"); sys.exit(0 if ok else 1)
