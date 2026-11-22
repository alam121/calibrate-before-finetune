#!/usr/bin/env python3
"""Rebuttal: rerun the genuine LIBERO->CALVIN direct vs calibrated evaluation (paper: 12% vs 4%) with
per-sequence logging, so the two can be compared with a paired exact McNemar test. Same protocol, checkpoint,
calibrator and sequence seed (1729) as the 5 Sep run; only the results root differs."""
import json, subprocess
import run_robustness_sweep as R

def main():
    p = json.loads((R.HERE / "crossdomain_protocol.generated.json").read_text())
    p["paths"]["results_root"] = "calibrate-before-finetune/results/task_free_calibration/crossdomain_paired"
    proto = R.HERE / "crossdomain_paired.generated.json"
    proto.write_text(json.dumps(p, indent=2) + "\n")
    for m in ("crossdomain_direct", "crossdomain_calibrated"):
        if (R.REPO / f"results/task_free_calibration/crossdomain_paired/{m}__model-seed-official__n-100/results.json").exists():
            continue
        cmd = [R.PYTHON, "-u", str(R.RUNNER), "--protocol", str(proto), "--workspace", str(R.WORKSPACE),
               "--method", m, "--model-seed", "official", "--num-sequences", "100",
               "--sequence-seed", "1729", "--skip-memory", "--overwrite"]
        if subprocess.run(cmd, cwd=R.REPO, env=R.ENV).returncode:
            raise SystemExit(f"FAILED {m}")
        print("DONE", m, flush=True)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
