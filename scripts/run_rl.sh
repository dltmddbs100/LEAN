#!/bin/bash
# RL fine-tuning of the sentence compressor with RLOO against a frozen LLM reader.
#
#   bash scripts/run_rl.sh                          # configs/rl_config.yaml
#   bash scripts/run_rl.sh configs/my_config.yaml   # custom config
#
# This script owns the full run: it starts the standalone vLLM reader server on its
# own GPU, waits for it to become healthy, launches distributed training, and tears
# the server down on exit (any exit path).
#
# The reader runs as a SEPARATE PROCESS rather than in-process on purpose: it then
# carries no torch.distributed state and cannot deadlock against the accelerate
# process group. The trainer reaches it over HTTP.
#
# GPU layout (defaults): training on GPUs 0,1,2 and the reader on the GPU named by
# `reader_gpu` in the config (3). Total 4 GPUs.
#
# Environment overrides:
#   TRAIN_DEVICE  comma-separated GPU ids for training  (default: 0,1,2)
#   NUM_GPUS      processes for accelerate              (default: ids in TRAIN_DEVICE)
#   VLLM_LOG      vLLM server log path                  (default: logs/vllm_server.log)
set -e

cd "$(dirname "$0")/.."

CONFIG="${1:-configs/rl_config.yaml}"
shift || true

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export WANDB_PROJECT="${WANDB_PROJECT:-LEAN}"

TRAIN_DEVICE="${TRAIN_DEVICE:-0,1,2}"
NUM_GPUS="${NUM_GPUS:-$(awk -F',' '{print NF}' <<< "${TRAIN_DEVICE}")}"

# ---- Read reader server settings from the config (single source of truth) ----
read_cfg() { python -c "import yaml;print(yaml.safe_load(open('${CONFIG}')).get('$1',''))"; }
READER_MODEL=$(read_cfg reader_model)
READER_GPU=$(read_cfg reader_gpu)
READER_GMU=$(read_cfg reader_gpu_memory_utilization)
READER_HOST=$(read_cfg reader_host)
READER_PORT=$(read_cfg reader_port)
: "${READER_HOST:=127.0.0.1}"
: "${READER_PORT:=8000}"
: "${READER_GMU:=0.9}"

VLLM_LOG="${VLLM_LOG:-logs/vllm_server.log}"
mkdir -p "$(dirname "${VLLM_LOG}")"

# ---- Launch the standalone vLLM reader server on its own GPU ----
echo "[run_rl] starting vLLM server: model=${READER_MODEL} gpu=${READER_GPU} port=${READER_PORT} log=${VLLM_LOG}"
CUDA_VISIBLE_DEVICES="${READER_GPU}" python -m vllm.entrypoints.openai.api_server \
  --model "${READER_MODEL}" \
  --port "${READER_PORT}" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization "${READER_GMU}" \
  > "${VLLM_LOG}" 2>&1 &
SERVER_PID=$!

# Make sure the server is torn down when training exits (any reason).
cleanup() {
  echo "[run_rl] stopping vLLM server (pid ${SERVER_PID})"
  kill "${SERVER_PID}" 2>/dev/null || true
  pkill -P "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

# ---- Wait for the server to become healthy (model load can take minutes) ----
echo "[run_rl] waiting for vLLM server health at http://${READER_HOST}:${READER_PORT} ..."
for i in $(seq 1 300); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[run_rl] vLLM server died during startup — see ${VLLM_LOG}"; exit 1
  fi
  if curl -sf "http://${READER_HOST}:${READER_PORT}/health" >/dev/null 2>&1; then
    echo "[run_rl] vLLM server is up."; break
  fi
  sleep 2
  if [ "$i" -eq 300 ]; then
    echo "[run_rl] vLLM server failed to become healthy in time — see ${VLLM_LOG}"; exit 1
  fi
done

# ---- Launch RL training (reader is reached over HTTP) ----
echo "[run_rl] config=${CONFIG} train devices=${TRAIN_DEVICE} processes=${NUM_GPUS}"
CUDA_VISIBLE_DEVICES="${TRAIN_DEVICE}" accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  --multi_gpu \
  src/rl/train.py --config "${CONFIG}" "$@"

# ---- Teardown vLLM server ----
cleanup
trap - EXIT

echo "[run_rl] done. Final policy written to {output_dir}/last."
