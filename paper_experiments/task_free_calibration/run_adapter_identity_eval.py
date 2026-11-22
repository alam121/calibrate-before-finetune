#!/usr/bin/env python3
"""Ablation for Exp. 1: evaluate the trained ttl_adapter_ft_N100 checkpoints with the learned output adapter
replaced by the identity (OPENVLA_OUTPUT_ADAPTER_IDENTITY=1). Same protocol as the adapter evaluation:
native_clean method, n=100, sequence seed 1729. Results: <run>_<step>_idadapter under target_task_learning_rebuttal/."""
import json, os, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
PKG = REPO / "paper_experiments/task_free_calibration"
RUN_ROOT = WORKSPACE / "final_results/target_task_learning_runs"
RUNNER = REPO / "paper_experiments/calvin_baselines/run_protocol.py"
RESULTS = "calibrate-before-finetune/results/task_free_calibration/target_task_learning_rebuttal"
PYTHON = os.path.expanduser("~/miniconda3/bin/python")
RID = "ttl_adapter_ft_N100"

e = os.environ.copy()
for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "_CE_CONDA", "_CE_M"):
    e.pop(k, None)
for step in (5000, 10000, 15000, 20000):
    c = RUN_ROOT / f"{RID}--{step}_chkpt"
    assert c.is_dir(), c
    method = f"{RID}_{step}_idadapter"
    if (WORKSPACE / RESULTS / f"{method}__model-seed-0__n-100" / "results.json").exists():
        print("skip", method); continue
    base = json.loads((PKG / "controlled_interface_protocol.json").read_text())
    m = json.loads(json.dumps(base["methods"]["native_clean"]))
    m["description"] = f"Ablation: {RID} checkpoint {step} with its learned output adapter replaced by the identity."
    m["model_seeds"] = {"0": str(c)}
    m["environment"]["OPENVLA_OUTPUT_ADAPTER"] = "1"
    m["environment"]["OPENVLA_OUTPUT_ADAPTER_IDENTITY"] = "1"
    base["methods"] = {method: m}
    base["paths"]["results_root"] = RESULTS
    proto = PKG / f"{method}.generated.json"
    proto.write_text(json.dumps(base, indent=2) + "\n")
    print(f"=== EVAL {method} {time.ctime()} ===", flush=True)
    if subprocess.run([PYTHON, "-u", str(RUNNER), "--protocol", str(proto), "--workspace", str(WORKSPACE),
                       "--method", method, "--model-seed", "0", "--num-sequences", "100",
                       "--sequence-seed", "1729", "--skip-memory", "--overwrite"], cwd=REPO, env=e).returncode:
        raise SystemExit(f"FAILED eval {method}")
print("IDADAPTER DONE", time.ctime(), flush=True)
