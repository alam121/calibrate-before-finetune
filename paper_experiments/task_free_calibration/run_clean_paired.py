#!/usr/bin/env python3
"""Rebuttal: rerun the native clean OpenVLA (paper: 87%, seed 1729) with per-sequence logging so the
'calibrated 90% is indistinguishable from clean 87%' claim gets a paired McNemar test against taskfree_paired."""
import json, subprocess
import run_robustness_sweep as R
p = json.loads((R.HERE / "controlled_interface_protocol.json").read_text())
p["methods"] = {"native_clean": p["methods"]["native_clean"]}
p["paths"]["results_root"] = "calibrate-before-finetune/results/task_free_calibration/clean_paired"
proto = R.HERE / "clean_paired.generated.json"; proto.write_text(json.dumps(p, indent=2) + "\n")
cmd = [R.PYTHON, "-u", str(R.RUNNER), "--protocol", str(proto), "--workspace", str(R.WORKSPACE),
       "--method", "native_clean", "--model-seed", "0", "--num-sequences", "100",
       "--sequence-seed", "1729", "--skip-memory", "--overwrite"]
raise SystemExit("FAILED clean" if subprocess.run(cmd, cwd=R.REPO, env=R.ENV).returncode else print("ALL DONE", flush=True))
