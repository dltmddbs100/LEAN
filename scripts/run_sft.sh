#!/bin/bash
# SFT warm-start.  bash scripts/run_sft.sh [config]
# Env: DEVICE (default 0,1,2,3), NUM_GPUS (default: count of DEVICE).
# The reference run used 4 GPUs x per-device batch 128; scale batch_size if you
# change the GPU count, or the step count moves.
set -e

cd "$(dirname "$0")/.."

CONFIG="${1:-configs/sft_config.yaml}"
shift || true

DEVICE="${DEVICE:-0,1,2,3}"
NUM_GPUS="${NUM_GPUS:-$(awk -F',' '{print NF}' <<< "${DEVICE}")}"

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export WANDB_PROJECT="${WANDB_PROJECT:-LEAN}"

echo "[run_sft] config=${CONFIG} devices=${DEVICE} processes=${NUM_GPUS}"

CUDA_VISIBLE_DEVICES="${DEVICE}" accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  --multi_gpu \
  src/sft/train.py --config "${CONFIG}" "$@"

echo "[run_sft] done. Checkpoints under the config's output_dir."
