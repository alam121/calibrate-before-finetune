#!/usr/bin/env python3
"""Rebuttal: spread of closed-loop success over independent calibration draws at each budget.

Draw 0 is the original subset used in the paper (first shards, results/.../budget_ablation).
Draws 1..N pick a random set of target calibration episodes (seeded), fit a calibrator,
and evaluate the frozen native OFT under the hidden axis-swap on 100 sequences (seed 1729).

usage: python run_budget_draws.py [--draws 1 2 3 4] [--budgets 64 320 640]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

import run_budget_ablation as B

RESULTS = B.REPO / "results/task_free_calibration/budget_draws"


def subset(budget: int, draw: int) -> Path:
    dest = B.DATA / f"calvin_axis_swap_seed201_budget{budget}_draw{draw}"
    if (dest / "manifest.json").exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    shards = sorted(B.TARGET.glob("calibration_episode_*.npz"))
    k = max(2, math.ceil(budget / 64))
    rng = np.random.default_rng(1000 * budget + draw)
    picked = [shards[i] for i in sorted(rng.choice(len(shards), size=k, replace=False))]
    base, rem = divmod(budget, k)
    for idx, (src, cnt) in enumerate(zip(picked, [base + int(i < rem) for i in range(k)])):
        with np.load(src, allow_pickle=False) as z:
            np.savez_compressed(dest / f"calibration_episode_{idx:05d}.npz", **{key: z[key][:cnt] for key in z.files})
    man = json.loads((B.TARGET / "manifest.json").read_text())
    man.update({"kind": "task_free_calibration_budget_draw", "transition_budget": budget, "draw": draw,
                "shards": [p.name for p in picked], "episodes_complete": k,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    (dest / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return dest


def fit(budget: int, draw: int, target: Path) -> Path:
    out = B.DATA / f"calibrator_calvin_axis_swap_budget{budget}_draw{draw}_seed201.json"
    if out.exists():
        return out
    cmd = ["conda", "run", "--no-capture-output", "-n", "openvla-oft", "python", "-u",
           str(B.PACKAGE / "fit_calibrator.py"), "--source", str(B.SOURCE), "--target", str(target),
           "--output", str(out), "--source-orientation", "euler_xyz", "--target-orientation", "euler_xyz",
           "--source-gripper-width", "1", "--target-gripper-width", "1", "--split-seed", "1729"]
    subprocess.run(cmd, cwd=B.REPO, check=True)
    return out


def protocol(cals: dict[str, Path]) -> Path:
    p = json.loads(B.BASE_PROTOCOL.read_text())
    tpl = p["methods"]["native_task_free_calibrated"]
    methods = {}
    for name, cal in cals.items():
        m = json.loads(json.dumps(tpl))
        m["description"] = f"Frozen VLA, task-free calibration {name}."
        m["environment"]["CALVIN_TASK_FREE_CALIBRATION_PATH"] = str(cal.resolve())
        methods[name] = m
    p["methods"] = methods
    p["paths"]["results_root"] = "calibrate-before-finetune/results/task_free_calibration/budget_draws"
    out = B.PACKAGE / "budget_draws_protocol.generated.json"
    out.write_text(json.dumps(p, indent=2) + "\n")
    return out


def evaluate(proto: Path, name: str) -> None:
    if (RESULTS / f"{name}__model-seed-0__n-100" / "results.json").exists():
        return
    cmd = [os.path.expanduser("~/miniconda3/bin/python"), "-u", str(B.REPO / "paper_experiments/calvin_baselines/run_protocol.py"),
           "--protocol", str(proto), "--workspace", str(B.WORKSPACE), "--method", name, "--model-seed", "0",
           "--num-sequences", "100", "--sequence-seed", "1729", "--skip-memory", "--overwrite"]
    env = os.environ.copy()
    for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER", "_CE_CONDA", "_CE_M", "CONDA_SHLVL"):
        env.pop(k, None)
    subprocess.run(cmd, cwd=B.REPO, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", type=int, default=[64, 320, 640])
    ap.add_argument("--draws", nargs="+", type=int, default=[1, 2, 3, 4])
    a = ap.parse_args()
    cals = {f"budget_{b}_draw{d}": fit(b, d, subset(b, d)) for d in a.draws for b in a.budgets}
    proto = protocol(cals)
    for name in cals:          # draw-major order: every budget gets a draw before any gets a second
        evaluate(proto, name)
        print("DONE", name, flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
