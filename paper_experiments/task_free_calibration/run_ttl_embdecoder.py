#!/usr/bin/env python3
"""Rebuttal baseline (AAMAS 2705, kqTC: embodiment-alignment methods): UniAct-style embodiment decoder.

Identical recipe to the clean_ft arm (same base checkpoint, first-N CALVIN demos with CALVIN actions and statistics,
LoRA-32, lr 5e-4, 20k steps, checkpoints every 5k, evaluation n=100, sequence seed 1729) except:
  * the action head starts from the PRETRAINED source (LIBERO) action head instead of a fresh one
    (OPENVLA_ACTION_HEAD_INIT), playing the role of a universal / source-convention action head;
  * a learned nonlinear per-embodiment decoder a + MLP(a) (7-256-256-7, GELU, identity at init) maps its output to
    the target embodiment (OPENVLA_EMB_DECODER=1), trained jointly from the target demonstrations.
It is the learned, demonstration-supervised counterpart of the task-free affine map.
--no-decoder runs the control (pretrained source head + FT only; run id ttl_prehead_ft_N<n>).
Usage: run_ttl_embdecoder.py --n 100 --seed 0 [--no-decoder]
"""
import argparse, json, os, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
PKG = REPO / "paper_experiments/task_free_calibration"
FINETUNE = WORKSPACE / "openvla-oft/vla-scripts/finetune.py"
RUN_ROOT = WORKSPACE / "final_results/target_task_learning_runs"
LOGS = WORKSPACE / "final_results/target_task_learning_logs"
RUNNER = REPO / "paper_experiments/calvin_baselines/run_protocol.py"
RESULTS = "calibrate-before-finetune/results/task_free_calibration/target_task_learning_rebuttal"
CONDA = os.path.expanduser("~/miniconda3/bin/conda")
PYTHON = os.path.expanduser("~/miniconda3/bin/python")
BASE_MODEL = "moojink/openvla-7b-oft-finetuned-libero-spatial"
HEAD_INIT = next(Path.home().glob(".cache/huggingface/hub/models--moojink--openvla-7b-oft-finetuned-libero-spatial/snapshots/*/action_head--150000_checkpoint.pt"))
MAX_STEPS, SAVE_FREQ, VAL_FREQ, DECAY_AT = 20000, 5000, 2500, 15000


def env():
    e = os.environ.copy()
    for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER", "CONDA_SHLVL", "_CE_CONDA", "_CE_M"):
        e.pop(k, None)
    e.update(WANDB_MODE="offline", WANDB_SILENT="true", TOKENIZERS_PARALLELISM="false")
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-decoder", action="store_true", help="control: pretrained source head + FT, no decoder")
    a = ap.parse_args()
    rid = ("ttl_prehead_ft_N" if a.no_decoder else "ttl_embdec_ft_N") + f"{a.n}" + (f"_s{a.seed}" if a.seed else "")
    ck = lambda: sorted(RUN_ROOT.glob(f"{rid}--*_chkpt"), key=lambda p: int(p.name.split("--")[-1].split("_")[0]))
    e = env()
    if not ck():
        t = dict(e, OPENVLA_MAX_TRAIN_TRAJECTORIES=str(a.n), OPENVLA_ACTION_HEAD_INIT=str(HEAD_INIT))
        if not a.no_decoder:
            t["OPENVLA_EMB_DECODER"] = "1"
        t.pop("OPENVLA_OUTPUT_ADAPTER", None)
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
        m["description"] = ("Control: pretrained source head + FT, no decoder," if a.no_decoder else "Embodiment-decoder baseline: pretrained source head + learned nonlinear decoder,") + f" {a.n} demos, seed {a.seed}, ckpt {tag}."
        m["model_seeds"] = {"0": str(c)}
        if not a.no_decoder:
            m["environment"]["OPENVLA_EMB_DECODER"] = "1"
        base["methods"] = {method: m}
        base["paths"]["results_root"] = RESULTS
        proto = PKG / f"{method}.generated.json"
        proto.write_text(json.dumps(base, indent=2) + "\n")
        print(f"=== EVAL {method} {time.ctime()} ===", flush=True)
        if subprocess.run([PYTHON, "-u", str(RUNNER), "--protocol", str(proto), "--workspace", str(WORKSPACE),
                           "--method", method, "--model-seed", "0", "--num-sequences", "100",
                           "--sequence-seed", "1729", "--skip-memory", "--overwrite"], cwd=REPO, env=e).returncode:
            raise SystemExit(f"FAILED eval {method}")
    print("ALL DONE", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
