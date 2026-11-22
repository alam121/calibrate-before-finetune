#!/usr/bin/env python3
"""Aggregate the minimum-adaptation CALVIN runs and apply preregistered reliability criteria."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import statistics
import time


METHODS = ("calvin_action_head_only", "calvin_action_head_proprio")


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


def mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--wait-for-pid", type=int)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if args.wait_for_pid:
        while pid_exists(args.wait_for_pid):
            time.sleep(30)

    runs_root = workspace / "paper_experiments/calvin_baselines/runs"
    training_protocol = load_json(
        workspace / "calibrate-before-finetune/paper_experiments/calvin_training/minimum_adaptation_protocol.json"
    )
    criteria = training_protocol["reliability_criteria"]
    rows = []
    tasks = []
    summary = {"generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "methods": {}}

    for method in METHODS:
        method_rows = []
        for seed in ("0", "1", "2"):
            run_dir = runs_root / f"{method}__model-seed-{seed}__n-1000"
            manifest = load_json(run_dir / "manifest.json")
            container = load_json(run_dir / "results.json")
            result = next(iter(container.values()))
            row = {
                "method": method,
                "seed": int(seed),
                "avg_sequence_length": float(result["avg_seq_len"]),
                **{f"depth_{d}": float(result["chain_sr"][str(d)]) for d in range(1, 6)},
                "peak_gpu_memory_mib": (manifest.get("memory") or {}).get("peak_used_memory_mib"),
            }
            rows.append(row)
            method_rows.append(row)
            for task, counts in sorted(result["task_info"].items()):
                tasks.append({
                    "method": method,
                    "seed": int(seed),
                    "task": task,
                    "successes": int(counts["success"]),
                    "attempts": int(counts["total"]),
                    "success_rate": int(counts["success"]) / int(counts["total"]) if counts["total"] else None,
                })

        aggregate = {
            "avg_sequence_length": mean_sd([r["avg_sequence_length"] for r in method_rows]),
            **{f"depth_{d}": mean_sd([r[f"depth_{d}"] for r in method_rows]) for d in range(1, 6)},
            "nonzero_tasks_per_seed": [
                sum(1 for t in tasks if t["method"] == method and t["seed"] == r["seed"] and t["successes"] > 0)
                for r in method_rows
            ],
        }
        checks = {
            "three_seeds": len(method_rows) == 3,
            "mean_avg_sequence_length": aggregate["avg_sequence_length"]["mean"] >= criteria["mean_average_sequence_length_min"],
            "each_seed_avg_sequence_length": min(r["avg_sequence_length"] for r in method_rows) >= criteria["per_seed_average_sequence_length_min"],
            "mean_depth_1": 100 * aggregate["depth_1"]["mean"] >= criteria["mean_depth_1_success_min_percent"],
            "mean_depth_5": 100 * aggregate["depth_5"]["mean"] >= criteria["mean_depth_5_success_min_percent"],
            "each_seed_depth_1": 100 * min(r["depth_1"] for r in method_rows) >= criteria["per_seed_depth_1_success_min_percent"],
        }
        aggregate["reliability_checks"] = checks
        aggregate["reliable"] = all(checks.values())
        aggregate["seeds"] = method_rows
        summary["methods"][method] = aggregate

    output_root = workspace / "calibrate-before-finetune/paper"
    write_json(output_root / "minimum_adaptation_results.json", summary)
    for filename, data in (
        ("minimum_adaptation_results.csv", rows),
        ("minimum_adaptation_per_task_results.csv", tasks),
    ):
        with (output_root / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    lines = [
        "# Minimum Target Adaptation Results",
        "",
        "All entries use validation-selected checkpoints and 1,000 official CALVIN sequences per seed.",
        "",
        "| Condition | Avg. sequence length | D1 | D5 | Reliable? |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        value = summary["methods"][method]
        avg = value["avg_sequence_length"]
        d1 = value["depth_1"]
        d5 = value["depth_5"]
        lines.append(
            f"| {method} | {avg['mean']:.3f} ± {avg['sd']:.3f} | "
            f"{100*d1['mean']:.1f} ± {100*d1['sd']:.1f}% | "
            f"{100*d5['mean']:.1f} ± {100*d5['sd']:.1f}% | "
            f"{'Yes' if value['reliable'] else 'No'} |"
        )
    lines += [
        "",
        "Reliability was judged using the thresholds frozen in `minimum_adaptation_protocol.json` before evaluation.",
    ]
    (output_root / "MINIMUM_ADAPTATION_RESULTS.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
