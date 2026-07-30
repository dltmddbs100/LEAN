#!/bin/bash
# SFT warm-start for the sentence compressor.
#
#   bash scripts/run_sft.sh                          # configs/sft_config.yaml
#   bash scripts/run_sft.sh configs/my_config.yaml   # custom config
#
# Environment overrides:
#   DEVICE    comma-separated GPU ids           (default: 0,1,2,3)
#   NUM_GPUS  processes for accelerate          (default: number of ids in DEVICE)
#
# The reference run used 4 GPUs x per-device batch 128 = effective batch 512.
# Changing the GPU count changes the effective batch and therefore the step count;
# scale `batch_size` in the config to keep the effective batch at 512.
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
