#!/usr/bin/env python3
"""Rebuttal fine-tuning arms (AAMAS 2705), same recipe as run_target_task_learning.py (LoRA-32, lr 5e-4, 20k steps,
first-N RLDS demos, checkpoints 5k/10k/15k/20k, eval n=100 at sequence seed 1729):

  clean_ft      naive FT (CALVIN actions)                                       -- Exp. 3 extra seeds
  calib_ft      Calibration+FT with the paper's task-free calibrator_seed101    -- Exp. 3 extra seeds
  democalib_ft  Calibration+FT with the TARGET map fitted from the same N fine-tuning demos (source map unchanged,
                task-free LIBERO), and its own relabel statistics                -- Exp. 2

Usage: run_ttl_rebuttal.py --arm democalib_ft --n 100 --seed 0
"""
import argparse, json, os, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
PKG = REPO / "paper_experiments/task_free_calibration"
DATA = REPO / "data/task_free_calibration"
FINETUNE = WORKSPACE / "openvla-oft/vla-scripts/finetune.py"
RUN_ROOT = WORKSPACE / "final_results/target_task_learning_runs"
LOGS = WORKSPACE / "final_results/target_task_learning_logs"
RUNNER = REPO / "paper_experiments/calvin_baselines/run_protocol.py"
RESULTS = "calibrate-before-finetune/results/task_free_calibration/target_task_learning_rebuttal"
CONDA, PYTHON = os.path.expanduser("~/miniconda3/bin/conda"), os.path.expanduser("~/miniconda3/bin/python")
BASE_MODEL = "moojink/openvla-7b-oft-finetuned-libero-spatial"
MAX_STEPS, SAVE_FREQ, VAL_FREQ, DECAY_AT = 20000, 5000, 2500, 15000
CAL = {"calib_ft": (DATA / "calibrator_seed101.json", DATA / "dataset_statistics_libero_convention.json"),
       "democalib_ft": (DATA / "calibrator_demofit_target_N100.json",
                        DATA / "dataset_statistics_libero_convention_demofit_N100.json")}


def env():
    e = os.environ.copy()
    for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "_CE_CONDA", "_CE_M"):
        e.pop(k, None)
    e.update(WANDB_MODE="offline", WANDB_SILENT="true", TOKENIZERS_PARALLELISM="false")
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("clean_ft", "calib_ft", "democalib_ft"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.arm == "democalib_ft":
        assert a.n == 100, "demo-fitted calibrator was fitted on the first 100 demos"
    rid = f"ttl_{a.arm}_N{a.n}_s{a.seed}"
    ck = lambda: sorted(RUN_ROOT.glob(f"{rid}--*_chkpt"), key=lambda p: int(p.name.split("--")[-1].split("_")[0]))
    e = env()
    if not ck():
        t = dict(e, OPENVLA_MAX_TRAIN_TRAJECTORIES=str(a.n))
        if a.arm in CAL:
            for p in CAL[a.arm]:
                assert p.exists(), p
            t["OPENVLA_CALIBRATOR_RELABEL_PATH"], t["OPENVLA_RELABEL_STATISTICS_PATH"] = map(str, CAL[a.arm])
        cmd = [CONDA, "run", "--no-capture-output", "-n", "openvla-oft", "torchrun", "--standalone", "--nnodes=1",
               "--nproc-per-node=1", str(FINETUNE), "--vla_path", BASE_MODEL,
               "--data_root_dir", str(WORKSPACE / "datasets/rlds"), "--dataset_name", "calvin_task_d",
               "--run_root_dir", str(RUN_ROOT), "--use_l1_regression", "True", "--use_diffusion", "False",
               "--use_film", "False", "--num_images_in_input", "2", "--use_proprio", "True",
               "--batch_size", "1", "--grad_accumulation_steps", "8", "--seed", str(a.seed),
               "--learning_rate", "5e-4", "--lr_warmup_steps", "1000", "--num_steps_before_decay", str(DECAY_AT),
               "--max_steps", str(MAX_STEPS + 1), "--use_val_set", "True", "--val_freq", str(VAL_FREQ),
               "--val_time_limit", "180", "--save_freq", str(SAVE_FREQ), "--save_latest_checkpoint_only", "False",
               "--image_aug", "True", "--use_lora", "True", "--lora_rank", "32",
               "--merge_lora_during_training", "True", "--run_id_override", rid]
        print(f"=== TRAIN {rid} {time.ctime()} ===", flush=True)
        with open(LOGS / f"{rid}.log", "w") as fh:
            rc = subprocess.run(cmd, cwd=WORKSPACE / "openvla-oft", env=t, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc or not ck():
            raise SystemExit(f"FAILED training {rid} rc={rc}")
    for c in ck():
        tag = c.name.split("--")[-1].split("_")[0]
        method = f"{rid}_{tag}"
        if (WORKSPACE / RESULTS / f"{method}__model-seed-0__n-100" / "results.json").exists():
            continue
        base = json.loads((PKG / "controlled_interface_protocol.json").read_text())
        m = json.loads(json.dumps(base["methods"]["native_clean"]))
        m["description"] = f"Target-task learning rebuttal arm {a.arm}, {a.n} demos, seed {a.seed}, ckpt {tag}."
        m["model_seeds"] = {"0": str(c)}
        if a.arm in CAL:  # convert LIBERO-convention outputs to CALVIN client-side with the same calibrator
            m["client_environment"] = {"CALVIN_CLIENT_CALIBRATION_PATH": str(CAL[a.arm][0].resolve()),
                                       "CALVIN_TASK_FREE_CALIBRATION_CODE": str(REPO)}
            m["environment"]["CALVIN_TASK_FREE_CALIBRATION_PATH"] = ""
        base["methods"] = {method: m}
        base["paths"]["results_root"] = RESULTS
        proto = PKG / f"{method}.generated.json"
        proto.write_text(json.dumps(base, indent=2) + "\n")
        print(f"=== EVAL {method} {time.ctime()} ===", flush=True)
        if subprocess.run([PYTHON, "-u", str(RUNNER), "--protocol", str(proto), "--workspace", str(WORKSPACE),
                           "--method", method, "--model-seed", "0", "--num-sequences", "100",
                           "--sequence-seed", "1729", "--skip-memory", "--overwrite"], cwd=REPO, env=e).returncode:
            raise SystemExit(f"FAILED eval {method}")
    print("ALL DONE", rid, time.ctime(), flush=True)


if __name__ == "__main__":
    main()
