#!/usr/bin/env python3
"""Rebuild merged checkpoints for a run resumed from a merged base, from the small files only
(lora_adapter/ + action_head + proprio_projector + configs), on CPU so it never touches the GPU.

merged_N = base (the merged 20k checkpoint the run resumed from) + lora_adapter of checkpoint N,
exactly what finetune.py does with --merge_lora_during_training True.

Run with the openvla-oft env python:
  merge_cont_checkpoints.py --run ttl_clean_ft_N100_cont --base ttl_clean_ft_N100--20000_chkpt
"""
import argparse, sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq

RUN_ROOT = Path(__file__).resolve().parents[3] / "final_results/target_task_learning_runs"
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--base", required=True)
a = ap.parse_args()
base_dir = RUN_ROOT / a.base
assert (base_dir / "model.safetensors.index.json").exists(), f"{base_dir} is not a merged model"
todo = [c for c in sorted(RUN_ROOT.glob(f"{a.run}--*_chkpt")) if not (c / "model.safetensors.index.json").exists()]
if not todo:
    sys.exit("nothing to merge")
for c in todo:
    assert (c / "lora_adapter").is_dir(), f"{c} has no lora_adapter/"
    print(f"merging {c.name} onto {a.base} (CPU)", flush=True)
    vla = AutoModelForVision2Seq.from_pretrained(base_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                 trust_remote_code=True)
    merged = PeftModel.from_pretrained(vla, c / "lora_adapter").merge_and_unload()
    merged.save_pretrained(c)
    del vla, merged
    print(f"saved {c}", flush=True)
