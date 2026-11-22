#!/usr/bin/env python3
"""Evaluate every validation-selected minimum-adaptation checkpoint on CALVIN."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
BASE_PROTOCOL = HERE / "protocol.json"
RUNNER = HERE / "run_protocol.py"


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=HERE.parents[2])
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument(
        "--training-state",
        type=Path,
        default=Path("final_results/calvin_minimum_adaptation_logs/queue_state.json"),
    )
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    training_state_path = (
        args.training_state if args.training_state.is_absolute() else workspace / args.training_state
    )
    state_path = workspace / "final_results/calvin_minimum_adaptation_logs/evaluation_queue_state.json"
    generated_protocol = HERE / "minimum_adaptation_evaluation_protocol.generated.json"
    previous_state = load_json(state_path) if state_path.exists() else {}
    state = {
        "started_utc": previous_state.get(
            "started_utc", dt.datetime.now(dt.timezone.utc).isoformat()
        ),
        "resumed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "waiting" if args.wait_for_pid else "running",
        "runs": previous_state.get("runs", {}),
    }
    write_json(state_path, state)

    if args.wait_for_pid:
        while pid_exists(args.wait_for_pid):
            time.sleep(30)

    training = load_json(training_state_path)
    if training.get("status") != "completed":
        state["status"] = "blocked_training_incomplete"
        state["training_status"] = training.get("status")
        write_json(state_path, state)
        return 2

    model_seeds: dict[str, dict[str, str]] = {
        "calvin_action_head_only": {},
        "calvin_action_head_proprio": {},
    }
    for condition, method in (
        ("action_head_only", "calvin_action_head_only"),
        ("action_head_proprio", "calvin_action_head_proprio"),
    ):
        for seed in ("0", "1", "2"):
            selected = training["runs"][f"{condition}:{seed}"].get("selected_checkpoint")
            if not selected or not Path(selected).exists():
                state["status"] = "blocked_missing_selected_checkpoint"
                state["missing"] = f"{condition}:{seed}"
                write_json(state_path, state)
                return 3
            model_seeds[method][seed] = selected

    protocol = load_json(BASE_PROTOCOL)
    common = {
        "kind": "server",
        "base_checkpoint": "moojink/openvla-7b-oft-finetuned-libero-spatial",
    }
    protocol["methods"]["calvin_action_head_only"] = {
        **common,
        "description": "Frozen LIBERO-trained VLA with a CALVIN-trained action head only.",
        "model_seeds": model_seeds["calvin_action_head_only"],
        "environment": {
            "CALVIN_NATIVE_POLICY": "1",
            "CALVIN_ADAPTER_PATH": "",
            "OPENVLA_TASK_SUITE": "calvin_task_d",
            "CALVIN_STATIC_ONLY": "0",
            "CALVIN_NUM_IMAGES_IN_INPUT": "2",
            "CALVIN_USE_PROPRIO": "0"
        },
    }
    protocol["methods"]["calvin_action_head_proprio"] = {
        **common,
        "description": "Frozen LIBERO-trained VLA with CALVIN-trained action head and proprio projector.",
        "model_seeds": model_seeds["calvin_action_head_proprio"],
        "environment": {
            "CALVIN_NATIVE_POLICY": "1",
            "CALVIN_ADAPTER_PATH": "",
            "OPENVLA_TASK_SUITE": "calvin_task_d",
            "CALVIN_STATIC_ONLY": "0",
            "CALVIN_NUM_IMAGES_IN_INPUT": "2",
            "CALVIN_USE_PROPRIO": "1"
        },
    }
    write_json(generated_protocol, protocol)
    state["generated_protocol"] = str(generated_protocol)
    write_json(state_path, state)

    for method in ("calvin_action_head_only", "calvin_action_head_proprio"):
        for seed in ("0", "1", "2"):
            key = f"{method}:{seed}"
            run_dir = (
                workspace
                / protocol["paths"]["results_root"]
                / f"{method}__model-seed-{seed}__n-1000"
            )
            results_path = run_dir / "results.json"
            if results_path.exists():
                state["runs"][key] = {
                    "status": "already_completed",
                    "return_code": 0,
                    "run_dir": str(run_dir),
                    "results": str(results_path),
                }
                write_json(state_path, state)
                continue
            state["status"] = "running"
            state["current"] = key
            write_json(state_path, state)
            command = [
                sys.executable,
                str(RUNNER),
                "--protocol",
                str(generated_protocol),
                "--workspace",
                str(workspace),
                "--method",
                method,
                "--model-seed",
                seed,
                "--num-sequences",
                "1000",
            ]
            if run_dir.exists() and any(run_dir.iterdir()):
                command.append("--overwrite")
            result = subprocess.run(command, cwd=HERE)
            state["runs"][key] = {
                "status": "completed" if result.returncode == 0 else "failed",
                "return_code": result.returncode,
                "run_dir": str(run_dir),
                "results": str(run_dir / "results.json"),
            }
            write_json(state_path, state)
            if result.returncode:
                state["status"] = "failed"
                write_json(state_path, state)
                return result.returncode

    state.pop("current", None)
    state["status"] = "completed"
    state["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    write_json(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
