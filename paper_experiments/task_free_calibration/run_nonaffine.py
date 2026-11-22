#!/usr/bin/env python3
"""Rebuttal: hidden interfaces that are NOT affine (answers "affine calibrator vs affine distortion").

The hidden interface is the paper's axis swap H (+ gripper inversion) followed by an element-wise
non-affine actuator response N, i.e. the robot executes clip(N(a H)). For each N:
  1. collect 20 x 64 task-free target transitions under N(.H)   (seed 201, same excitation as the paper)
  2. fit the same affine calibrator as the paper (task-free source seed 101 + this target)
  3. evaluate the frozen native OFT (n=100, sequence seed 1729):
       hidden            no repair
       calibrated        affine task-free calibrator
       affine_oracle     exact inverse of the affine part H only (best affine repair that ignores N)

Variants: tanh (saturating, invertible), power (gamma 0.6, invertible), deadband 0.02 (non-invertible near 0).
Policy commands are 2-3x larger than the excitation (median |a| ~0.1-0.15 vs ~0.05), so the affine calibrator
is identified in a different operating region from the one the policy uses.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import run_robustness_sweep as R

RESULTS = R.REPO / "results/task_free_calibration/nonaffine"
H = R.DISTORTIONS["axis_swap"]["matrix"]
VARIANTS = {
    "tanh2": {"kind": "tanh", "k": 2.0},
    "power06": {"kind": "power", "gamma": 0.6},
    # 0.15 was collected first: every excitation command (|u| ~ 0.05 after H) fell inside it, the robot never
    # moved and the target fit is degenerate (held-out R2 = -8.1). Kept on disk as an identifiability finding,
    # not evaluated. 0.02 is a realistic stiction band that excitation and policy commands both exceed.
    "deadband002": {"kind": "deadband", "width": 0.02},
}
SEED = 201
ORACLE = R.DATA / "calibrator_oracle_axis_swap.json"
METHODS = ("native_hidden_interface", "native_task_free_calibrated", "native_oracle_affine")


def env_with(nonlinear: dict) -> dict[str, str]:
    e = dict(R.ENV)
    e["CALVIN_DEPLOYMENT_NONLINEAR"] = json.dumps(nonlinear)
    return e


def run(cmd: list[str], cwd: Path, env: dict[str, str], label: str) -> None:
    print(f"\n--- {label} ---", flush=True)
    if subprocess.run(cmd, cwd=cwd, env=env).returncode:
        raise SystemExit(f"FAILED at {label}")


def collect(name: str) -> Path:
    out = R.DATA / f"calvin_nonaffine_{name}_seed{SEED}"
    if (out / "manifest.json").exists() and len(list(out.glob("*.npz"))) >= R.EPISODES:
        return out
    run([R.CONDA, "run", "--no-capture-output", "-n", "calvin_venv", "python", "-u",
         str(R.HERE / "collect_calibration.py"),
         "--dataset-path", str(R.WORKSPACE / "calvin/dataset/task_D_D"), "--output", str(out),
         "--episodes", str(R.EPISODES), "--steps-per-episode", str(R.STEPS), "--seed", str(SEED),
         "--action-matrix", json.dumps(H), "--gripper-polarity", "-1"],
        R.WORKSPACE / "calvin", env_with(VARIANTS[name]), f"collect {name}")
    man = json.loads((out / "manifest.json").read_text())
    man["deployment_nonlinear"] = VARIANTS[name]
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return out


def fit(name: str, target: Path) -> Path:
    out = R.DATA / f"calibrator_nonaffine_{name}_seed{SEED}.json"
    if out.exists():
        return out
    run([R.CONDA, "run", "--no-capture-output", "-n", "openvla-oft", "python", "-u",
         str(R.HERE / "fit_calibrator.py"), "--source", str(R.SOURCE), "--target", str(target),
         "--output", str(out), "--source-orientation", "euler_xyz", "--target-orientation", "euler_xyz",
         "--source-gripper-width", "1", "--target-gripper-width", "1", "--split-seed", "1729"],
        R.REPO, R.ENV, f"fit {name}")
    return out


def protocol(name: str, calibrator: Path) -> Path:
    base = json.loads(R.BASE_PROTOCOL.read_text())
    client = {"CALVIN_DEPLOYMENT_ACTION_MATRIX": json.dumps(H),
              "CALVIN_DEPLOYMENT_GRIPPER_POLARITY": "-1",
              "CALVIN_DEPLOYMENT_NONLINEAR": json.dumps(VARIANTS[name])}
    m = base["methods"]
    oracle = json.loads(json.dumps(m["native_task_free_calibrated"]))
    oracle["environment"]["CALVIN_TASK_FREE_CALIBRATION_PATH"] = str(ORACLE)
    oracle["description"] = "Exact inverse of the affine part H only (ignores the nonlinearity)."
    m["native_oracle_affine"] = oracle
    m["native_task_free_calibrated"]["environment"]["CALVIN_TASK_FREE_CALIBRATION_PATH"] = str(calibrator)
    m["native_hidden_interface"]["description"] = f"axis swap H then non-affine {VARIANTS[name]}"
    for k in METHODS:
        m[k]["client_environment"] = dict(client)
    base["methods"] = {k: m[k] for k in METHODS}
    base["paths"]["results_root"] = f"calibrate-before-finetune/results/task_free_calibration/nonaffine/{name}"
    out = R.HERE / f"nonaffine_{name}.generated.json"
    out.write_text(json.dumps(base, indent=2) + "\n")
    return out


def evaluate(proto: Path, name: str, method: str) -> None:
    rdir = RESULTS / name / f"{method}__model-seed-0__n-{R.N}"
    if (rdir / "results.json").exists():
        return
    run([R.PYTHON, "-u", str(R.RUNNER), "--protocol", str(proto), "--workspace", str(R.WORKSPACE),
         "--method", method, "--model-seed", "0", "--num-sequences", str(R.N),
         "--sequence-seed", str(R.SEQUENCE_SEED), "--skip-memory", "--overwrite"],
        R.REPO, R.ENV, f"eval {method} @ {name}")


def main() -> int:
    assert ORACLE.exists(), ORACLE
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in VARIANTS:
        target = collect(name)
        cal = fit(name, target)
        proto = protocol(name, cal)
        for method in METHODS:
            evaluate(proto, name, method)
            print("DONE", name, method, flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
