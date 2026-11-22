#!/usr/bin/env python3
"""Evaluate every saved checkpoint of a naive-FT (clean_ft) run with the exact protocol of the fine-tuning study:
native_clean method, n=100, sequence seed 1729, results under target_task_learning_rebuttal/. Skips checkpoints
already evaluated. Usage: eval_ttl_checkpoints.py --run ttl_clean_ft_N100_cont [--steps 25000 30000 35000 40000]"""
import argparse, json, os, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
PKG = REPO / "paper_experiments/task_free_calibration"
RUN_ROOT = WORKSPACE / "final_results/target_task_learning_runs"
RUNNER = REPO / "paper_experiments/calvin_baselines/run_protocol.py"
RESULTS = "calibrate-before-finetune/results/task_free_calibration/target_task_learning_rebuttal"

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--steps", type=int, nargs="*")
a = ap.parse_args()
e = os.environ.copy()
for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "_CE_CONDA", "_CE_M"):
    e.pop(k, None)
cks = sorted(RUN_ROOT.glob(f"{a.run}--*_chkpt"), key=lambda p: int(p.name.split("--")[-1].split("_")[0]))
if a.steps:
    cks = [c for c in cks if int(c.name.split("--")[-1].split("_")[0]) in a.steps]
assert cks, f"no checkpoints {a.run}--*_chkpt under {RUN_ROOT}"
for c in cks:
    assert (c / "model.safetensors.index.json").exists() or list(c.glob("model-*.safetensors")), f"{c} is not a merged model"
    tag = c.name.split("--")[-1].split("_")[0]
    method = f"{a.run}_{tag}"
    if (WORKSPACE / RESULTS / f"{method}__model-seed-0__n-100" / "results.json").exists():
        print("skip", method); continue
    base = json.loads((PKG / "controlled_interface_protocol.json").read_text())
    m = json.loads(json.dumps(base["methods"]["native_clean"]))
    m["description"] = f"Naive FT continued from 20k, {a.run}, checkpoint {tag}."
    m["model_seeds"] = {"0": str(c)}
    base["methods"] = {method: m}
    base["paths"]["results_root"] = RESULTS
    proto = PKG / f"{method}.generated.json"
    proto.write_text(json.dumps(base, indent=2) + "\n")
    print(f"=== EVAL {method} {time.ctime()} ===", flush=True)
    if subprocess.run([os.path.expanduser("~/miniconda3/bin/python"), "-u", str(RUNNER), "--protocol", str(proto),
                       "--workspace", str(WORKSPACE), "--method", method, "--model-seed", "0",
                       "--num-sequences", "100", "--sequence-seed", "1729", "--skip-memory", "--overwrite"],
                      cwd=REPO, env=e).returncode:
        raise SystemExit(f"FAILED eval {method}")
    r = next(iter(json.loads((WORKSPACE / RESULTS / f"{method}__model-seed-0__n-100" / "results.json").read_text()).values()))
    print(f"RESULT {method} D1={r['chain_sr']['1']:.2f} avg_len={r['avg_seq_len']:.2f}", flush=True)
print("ALL DONE", time.ctime())
