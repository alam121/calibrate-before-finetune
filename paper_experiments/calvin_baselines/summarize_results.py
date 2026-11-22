#!/usr/bin/env python3
"""Build publication-ready baseline and per-task CSV files from protocol runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.runs.parent
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []

    for manifest_path in sorted(args.runs.glob("*/manifest.json")):
        run_dir = manifest_path.parent
        manifest = load_json(manifest_path)
        results_path = run_dir / "results.json"
        if manifest.get("status") != "complete" or not results_path.exists():
            continue
        results_container = load_json(results_path)
        if len(results_container) != 1:
            raise ValueError(f"Expected one result entry in {results_path}")
        result = next(iter(results_container.values()))
        chain = result["chain_sr"]
        row = {
            "run_id": manifest["run_id"],
            "method": manifest["method"],
            "model_seed": manifest["model_seed"],
            "num_sequences": manifest["num_sequences"],
            "avg_sequence_length": result["avg_seq_len"],
            **{f"success_depth_{depth}": chain.get(str(depth), chain.get(depth)) for depth in range(1, 6)},
            "peak_gpu_memory_mib": (manifest.get("memory") or {}).get("peak_used_memory_mib"),
        }
        rows.append(row)
        for task, values in sorted(result["task_info"].items()):
            successes = int(values["success"])
            attempts = int(values["total"])
            task_rows.append(
                {
                    "run_id": manifest["run_id"],
                    "method": manifest["method"],
                    "model_seed": manifest["model_seed"],
                    "task": task,
                    "successes": successes,
                    "attempts": attempts,
                    "success_rate": successes / attempts if attempts else None,
                }
            )

    for path, data in ((output / "baseline_results.csv", rows), (output / "per_task_results.csv", task_rows)):
        if not data:
            print(f"No completed data for {path.name}")
            continue
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
