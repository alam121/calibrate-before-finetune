#!/usr/bin/env bash
# Rebuttal fine-tuning runs on one Blackwell (B300) GPU.
#
# A) Continue naive FT ttl_clean_ft_N100 from 20k to 40k steps:
#   CROC_SECRET=<code> bash tools/b300_continue.sh    # everything: data, env, rebuild 20k, start + verify training
#   bash tools/b300_continue.sh status                # progress, validation loss, checkpoints
#   bash tools/b300_continue.sh pack                  # pack the small checkpoint files and croc-send them back
#
# B) Control: pretrained LIBERO action head + FT, no decoder (100 demos, 0 -> 20k steps, seed 0):
#   GPU=1 bash tools/b300_continue.sh prehead         # use a GPU that is not running (A)
#   bash tools/b300_continue.sh status prehead
#   bash tools/b300_continue.sh pack prehead
#
# Optional: WORK=<folder> (default ~/vla_cont), GPU=<index> (default 0).
# Safe to re-run: finished steps are skipped. Everything is logged to $WORK/setup.log.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$HOME/vla_cont}
GPU=${GPU:-0}
ENV_NAME=oft-b300
CK=$WORK/runs
BASE20=$CK/ttl_clean_ft_N100--20000_chkpt
EXP=cont; [ "${1:-}" = prehead ] || [ "${2:-}" = prehead ] && EXP=prehead
if [ $EXP = prehead ]; then RUN=ttl_prehead_ft_N100; else RUN=ttl_clean_ft_N100_cont; fi
LOG=$WORK/$RUN.log
PIDF=$WORK/$RUN.pid
OFT_COMMIT=e4287e94541f459edc4feabc4e181f537cd569a8
BASE_REPO=moojink/openvla-7b-oft-finetuned-libero-spatial
BASE_REV=6d0231af0e48c5985f1ff86908f4674b84bc049b
mkdir -p "$WORK/bin" "$CK" "$WORK/datasets/rlds"
export PATH=$WORK/bin:$PATH

say() { echo -e "\n\033[1m[$(date +%H:%M:%S)] $*\033[0m"; }
die() { echo -e "\n\033[31mERROR: $*\nStop here and message the first author (attach $WORK/setup.log).\033[0m"; exit 1; }

ensure_croc() {
  command -v croc >/dev/null && return
  local a; case $(uname -m) in x86_64) a=64bit ;; aarch64|arm64) a=ARM64 ;; *) die "unsupported CPU $(uname -m)" ;; esac
  local url; url=$(curl -fsSL https://api.github.com/repos/schollz/croc/releases/latest | grep -o "https://[^\"]*_Linux-$a\.tar\.gz" | head -1)
  [ -n "$url" ] || die "could not find a croc release"
  curl -fsSL "$url" | tar xz -C "$WORK/bin" croc
}

ensure_conda() {
  if command -v conda >/dev/null; then CONDA_BASE=$(conda info --base)
  elif [ -x "$WORK/miniforge/bin/conda" ]; then CONDA_BASE=$WORK/miniforge
  else
    say "Installing Miniforge (no conda found)"
    curl -fsSL -o "$WORK/miniforge.sh" "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
    bash "$WORK/miniforge.sh" -b -p "$WORK/miniforge"; CONDA_BASE=$WORK/miniforge
  fi
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
}

gpu_ok() {
  local out
  out=$(CUDA_VISIBLE_DEVICES=$GPU python - 2>&1 <<'EOF'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("matmul ok", (x @ x).float().abs().mean().item())
EOF
) || { echo "$out"; return 1; }
  echo "$out"
  ! grep -qi "not compatible\|no kernel image" <<<"$out"
}

train_alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

# ------------------------------------------------------------------ status / pack
if [ "${1:-}" = status ]; then
  train_alive && echo "training: RUNNING (pid $(cat "$PIDF"))" || echo "training: not running"
  echo "progress: $(tail -c 400 "$LOG" 2>/dev/null | tr '\r' '\n' | grep -a '%|' | tail -1)"
  echo "validation loss:"; grep -a VALIDATION_METRICS_JSON "$LOG" 2>/dev/null | python3 -c '
import sys, json
seen = {}
for l in sys.stdin:
    d = json.loads(l.split("VALIDATION_METRICS_JSON", 1)[1]); seen.setdefault(d["step"], []).append(d["loss"])
for s in sorted(seen): print(f"  step {s}: {sum(seen[s])/len(seen[s]):.4f}")'
  echo "checkpoints:"; ls -d "$CK"/$RUN--*_chkpt 2>/dev/null | sed 's#.*/#  #' || echo "  none yet"
  exit 0
fi
if [ "${1:-}" = pack ]; then
  ls -d "$CK"/$RUN--*_chkpt >/dev/null 2>&1 || die "no checkpoints yet"
  train_alive && echo "note: training is still running; packing the checkpoints saved so far"
  ensure_conda; conda activate "$ENV_NAME"
  cd "$CK"
  for c in $RUN--*_chkpt; do
    s=${c#$RUN--}; s=${s%_chkpt}
    [ -d "$c/lora_adapter" ] && [ -f "$c/action_head--${s}_checkpoint.pt" ] && [ -f "$c/proprio_projector--${s}_checkpoint.pt" ] \
      || die "$c is incomplete (needs lora_adapter/, action_head and proprio_projector files)"
  done
  tar czf cont_checkpoints_small.tgz --exclude='model-*.safetensors' --exclude='model.safetensors.index.json' $RUN--*_chkpt
  cp "$LOG" .
  { python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } > env_b300.txt 2>&1 || true
  ls -lh cont_checkpoints_small.tgz
  ensure_croc
  say "Sending. Give the code printed below to the first author privately (not in the GitHub issue)."
  croc send cont_checkpoints_small.tgz "$RUN.log" env_b300.txt
  exit 0
fi

exec > >(tee -a "$WORK/setup.log") 2>&1
if train_alive; then say "Training is already running (pid $(cat "$PIDF")). Use: bash $0 status"; exit 0; fi

# ------------------------------------------------------------------ 1. data
say "1/6 Data"
if [ ! -f "$WORK/handoff_cont/ckpt20k_small.tgz" ]; then
  if [ -f "$HOME/handoff_cont/ckpt20k_small.tgz" ]; then ln -sfn "$HOME/handoff_cont" "$WORK/handoff_cont"
  else
    [ -n "${CROC_SECRET:-}" ] || die "data not found. Run with CROC_SECRET=<code from the first author> bash $0"
    ensure_croc; (cd "$WORK" && croc --yes --overwrite)
  fi
fi
[ -f "$WORK/handoff_cont/calvin_task_d.tar" ] || die "download incomplete: $WORK/handoff_cont/calvin_task_d.tar missing"
[ -d "$WORK/datasets/rlds/calvin_task_d" ] || tar xf "$WORK/handoff_cont/calvin_task_d.tar" -C "$WORK/datasets/rlds"
[ -d "$BASE20/lora_adapter" ] || tar xzf "$WORK/handoff_cont/ckpt20k_small.tgz" -C "$CK"

# ------------------------------------------------------------------ 2. code
say "2/6 OpenVLA-OFT code (pinned commit + patch)"
if [ ! -d "$WORK/openvla-oft/.git" ]; then git clone -q https://github.com/moojink/openvla-oft.git "$WORK/openvla-oft"; fi
cd "$WORK/openvla-oft"
if git apply --reverse --check "$REPO_DIR/patches/openvla-oft.patch" 2>/dev/null; then echo "patch already applied"
else git checkout -q -f $OFT_COMMIT && git apply "$REPO_DIR/patches/openvla-oft.patch"; fi   # -f: replace an older patch

# ------------------------------------------------------------------ 3. environment
say "3/6 Python environment for Blackwell"
ensure_conda
if [ ! -f "$WORK/.env_ok" ]; then
  conda env list | grep -q "^$ENV_NAME " || conda create -y -q -n "$ENV_NAME" python=3.10
  conda activate "$ENV_NAME"
  ok=""
  for cu in cu130 cu129 cu128; do
    echo "trying PyTorch for $cu"
    pip install -q --upgrade --force-reinstall torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$cu" || continue
    if gpu_ok; then ok=$cu; break; fi
  done
  [ -n "$ok" ] || die "no PyTorch wheel (cu130/cu129/cu128) runs on this GPU; check the driver with nvidia-smi"
  pip freeze | grep -E "^(torch|torchvision|torchaudio)==" > "$WORK/torch-pin.txt"
  pip install -q -e . --no-deps
  pip install -q -c "$WORK/torch-pin.txt" "accelerate>=0.25.0" draccus==0.8.0 einops huggingface_hub json-numpy jsonlines \
    matplotlib peft==0.11.1 protobuf rich sentencepiece==0.1.99 timm==0.9.10 tokenizers==0.19.1 wandb \
    tensorflow==2.15.0 tensorflow_datasets==4.9.3 tensorflow_graphics==2021.12.3 diffusers==0.30.3 imageio safetensors \
    "transformers @ git+https://github.com/moojink/transformers-openvla-oft.git" \
    "dlimp @ git+https://github.com/moojink/dlimp_openvla"
  gpu_ok || die "PyTorch stopped working after installing the other packages"
  python -c "import prismatic, peft, transformers, tensorflow_datasets" || die "package import failed"
  touch "$WORK/.env_ok"
fi
conda activate "$ENV_NAME"

# ------------------------------------------------------------------ 4. rebuild + verify the 20k checkpoint
say "4/6 Base model download (and, for the continuation, rebuild + check the 20k checkpoint)"
[ -f "$WORK/base_libero_spatial/action_head--150000_checkpoint.pt" ] || \
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$BASE_REPO', revision='$BASE_REV', local_dir='$WORK/base_libero_spatial')"
if [ $EXP = cont ] && [ ! -f "$WORK/.ckpt20k_ok" ]; then
  CUDA_VISIBLE_DEVICES=$GPU python vla-scripts/merge_lora_weights_and_save.py \
    --base_checkpoint "$WORK/base_libero_spatial" --lora_finetuned_checkpoint_dir "$BASE20"
  python "$REPO_DIR/tools/ckpt_fingerprint.py" check "$BASE20" "$REPO_DIR/tools/ttl_clean_ft_N100--20000.fingerprint.json" \
    || die "rebuilt 20k checkpoint does not match the original"
  touch "$WORK/.ckpt20k_ok"
fi

# ------------------------------------------------------------------ 5. start training
used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
[ "${used:-0}" -lt 2000 ] || die "GPU $GPU is busy (${used} MiB used). Pick a free one: GPU=<index> bash $0 ${1:-}"
if [ $EXP = prehead ]; then
  say "5/6 Start training: pretrained LIBERO head + FT, no decoder, 0 -> 20k (same recipe as the paper's naive FT)"
  TRAIN_ARGS=(--vla_path "$WORK/base_libero_spatial" --learning_rate 5e-4 --lr_warmup_steps 1000 --num_steps_before_decay 15000 --max_steps 20001)
  export OPENVLA_ACTION_HEAD_INIT=$WORK/base_libero_spatial/action_head--150000_checkpoint.pt
  unset OPENVLA_EMB_DECODER OPENVLA_OUTPUT_ADAPTER
else
  say "5/6 Start training 20k -> 40k (constant lr 5e-5, batch 1 x grad-accum 8, one GPU)"
  TRAIN_ARGS=(--vla_path "$BASE20" --resume True --resume_step 20000 --learning_rate 5e-5 --lr_warmup_steps 0 --num_steps_before_decay 1000000 --max_steps 40001)
fi
export COLUMNS=200 CUDA_VISIBLE_DEVICES=$GPU OPENVLA_MAX_TRAIN_TRAJECTORIES=100 WANDB_MODE=offline WANDB_SILENT=true TOKENIZERS_PARALLELISM=false
[ -f "$LOG" ] && mv "$LOG" "$LOG.$(date +%s).old"
setsid nohup "$CONDA_BASE/envs/$ENV_NAME/bin/torchrun" --standalone --nnodes=1 --nproc-per-node=1 vla-scripts/finetune.py \
  "${TRAIN_ARGS[@]}" \
  --data_root_dir "$WORK/datasets/rlds" --dataset_name calvin_task_d --run_root_dir "$CK" \
  --use_l1_regression True --use_diffusion False --use_film False --num_images_in_input 2 --use_proprio True \
  --batch_size 1 --grad_accumulation_steps 8 --seed 0 \
  --use_val_set True --val_freq 2500 --val_time_limit 180 \
  --save_freq 5000 --save_latest_checkpoint_only False --image_aug True \
  --use_lora True --lora_rank 32 --merge_lora_during_training True \
  --run_id_override $RUN > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"

# ------------------------------------------------------------------ 6. verify the run
say "6/6 Checking the run (up to 20 min)"
for _ in $(seq 1 240); do
  sleep 5
  train_alive || { tail -30 "$LOG"; die "training exited during start-up"; }
  tail -c 2000 "$LOG" | tr '\r' '\n' | grep -aq "[0-9]/20001\|[0-9]/40001" && break
done
if [ $EXP = prehead ]; then c1=$(grep -ac "EMB_DECODER\] action head initialised from.*newly initialised: \[\]" "$LOG" || true)
else c1=$(grep -ac "Loading checkpoint.*20000_checkpoint" "$LOG" || true); fi
c2=$(grep -a -A1 "DEMO_BUDGET\] split restricted" "$LOG" | grep -ac "train\[:100\]" || true)   # rich may wrap the line
c3=$(grep -ac "Using training seed: 0" "$LOG" || true)
echo "start weights loaded ($EXP): $c1 | first 100 demos only: $c2 | seed 0: $c3"
if [ "$c1" -lt 1 ] || [ "$c2" -lt 1 ] || [ "$c3" -lt 1 ]; then
  kill -- -"$(cat "$PIDF")" 2>/dev/null || true
  die "start-up check failed, training stopped"
fi
say "All checks passed. Training runs in the background; you can log out."
if [ $EXP = prehead ]; then
  echo "  progress:            bash $0 status prehead"
  echo "  when 20k is saved:   bash $0 pack prehead"
else
  echo "  progress:            bash $0 status"
  echo "  when 40k is saved:   bash $0 pack      (35k is enough if you need the GPU back)"
fi
