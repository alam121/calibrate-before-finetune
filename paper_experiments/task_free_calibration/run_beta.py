#!/usr/bin/env python3
"""Rebuttal: closed-loop sensitivity to the excitation smoothing beta (paper uses 0.85).

Uses the task-free datasets collected on 2026-10-11 at beta 0.0 / 0.5 / 0.95 (clean source and axis-swap
target, both at the same beta, seed 101, same std 0.28/0.18). Fits the paper's calibrator for each beta and
evaluates the frozen native OFT under the hidden axis swap (n=100, sequence seed 1729).
"""
from __future__ import annotations

import json
import subprocess

import run_robustness_sweep as R

BETAS = ("0.0", "0.95", "0.5")
RESULTS = R.REPO / "results/task_free_calibration/beta_sensitivity"


def fit(beta: str) -> R.Path:
    out = R.DATA / f"calibrator_beta{beta}_axisswap.json"
    if out.exists():
        return out
    cmd = [R.CONDA, "run", "--no-capture-output", "-n", "openvla-oft", "python", "-u",
           str(R.HERE / "fit_calibrator.py"),
           "--source", str(R.DATA / f"calvin_beta{beta}_clean"), "--target", str(R.DATA / f"calvin_beta{beta}_axisswap"),
           "--output", str(out), "--source-orientation", "euler_xyz", "--target-orientation", "euler_xyz",
           "--source-gripper-width", "1", "--target-gripper-width", "1", "--split-seed", "1729"]
    if subprocess.run(cmd, cwd=R.REPO, env=R.ENV).returncode:
        raise SystemExit(f"FAILED fit beta {beta}")
    return out


def main() -> int:
    cals = {b: fit(b) for b in BETAS}
    base = json.loads(R.BASE_PROTOCOL.read_text())
    tpl = base["methods"]["native_task_free_calibrated"]
    methods = {}
    for b, cal in cals.items():
        m = json.loads(json.dumps(tpl))
        m["environment"]["CALVIN_TASK_FREE_CALIBRATION_PATH"] = str(cal)
        m["description"] = f"Task-free calibration with excitation smoothing beta={b} (both interfaces)."
        methods[f"beta_{b}"] = m
    base["methods"] = methods
    base["paths"]["results_root"] = "calibrate-before-finetune/results/task_free_calibration/beta_sensitivity"
    proto = R.HERE / "beta_sensitivity.generated.json"
    proto.write_text(json.dumps(base, indent=2) + "\n")
    for b in BETAS:
        if (RESULTS / f"beta_{b}__model-seed-0__n-{R.N}" / "results.json").exists():
            continue
        cmd = [R.PYTHON, "-u", str(R.RUNNER), "--protocol", str(proto), "--workspace", str(R.WORKSPACE),
               "--method", f"beta_{b}", "--model-seed", "0", "--num-sequences", str(R.N),
               "--sequence-seed", str(R.SEQUENCE_SEED), "--skip-memory", "--overwrite"]
        if subprocess.run(cmd, cwd=R.REPO, env=R.ENV).returncode:
            raise SystemExit(f"FAILED eval beta {b}")
        print("DONE beta", b, flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
