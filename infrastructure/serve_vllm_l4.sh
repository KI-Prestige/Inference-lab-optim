#!/usr/bin/env bash
set -euo pipefail

# Production launcher pinned to the verified L4 winning configuration (Notebooks 07-09).
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the verified ELVISIO--Qwen3-30B-A3B-AWQ/834359b0faf39073052b60d5775f1134cd2ed494 directory}"
VLLM_BIN_DIR="${VLLM_BIN_DIR:-/opt/inference-lab/.venv-vllm/bin}"
HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"

# FlashInfer JIT (used for FP8 KV cache on Ada Lovelace SM 8.9) invokes Ninja by name on PATH.
export PATH="${VLLM_BIN_DIR}:${PATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg

exec "${VLLM_BIN_DIR}/vllm" serve "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name qwen3-30b-a3b-awq \
  --model-impl vllm \
  --dtype float16 \
  --kv-cache-dtype fp8 \
  --load-format safetensors \
  --max-model-len 4352 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --generation-config vllm
