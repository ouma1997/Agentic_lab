#!/usr/bin/env bash
# Serve Qwen3.8-27B (FP8) with vLLM as the OpenAI-compatible API Agentic Lab uses (INSTALL.md, step 2).
# Run it in the vLLM environment, not in Agentic Lab's own .venv.
#
#   ./serve_model.sh                                        # weights from Hugging Face, one GPU
#   MODEL=/path/to/Qwen3.8-27B-FP8 ./serve_model.sh         # weights already downloaded
#   TP=N ./serve_model.sh                                   # split the model over N GPUs
#
# Settings (environment variables):
#   MODEL       Hugging Face id or local folder               (default Qwen/Qwen3.8-27B-FP8)
#   TP          number of GPUs the model is split over        (default 1)
#   GPU_UTIL    share of each GPU's memory vLLM may take       (default 0.85; leaves room for Cellpose)
#   MAX_LEN     context length in tokens                       (default 65536, as in the manuscript)
#   MAX_IMAGES  images per request                             (default 12)
#   KV_DTYPE    KV-cache type: fp8, or auto if fp8 is not supported on your GPU (default fp8)
#   MTP         1 = multi-token-prediction speculative decoding (faster; default 1), 0 = off
#   CPU_OFFLOAD_GB  GiB of weights per GPU kept in CPU memory (RAM) instead of GPU memory, when the
#               GPU is too small (CPU offloading; default 0 = off). Slower: INSTALL.md, step 2c
#   PORT        default 8000, which models.yaml expects (or set LOCAL_LLM_BASE_URL in src/utils/.env)
#   VLLM        the vllm executable                            (default: vllm on PATH)
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.8-27B-FP8}"
TP="${TP:-1}"
GPU_UTIL="${GPU_UTIL:-0.85}"
MAX_LEN="${MAX_LEN:-65536}"
MAX_IMAGES="${MAX_IMAGES:-12}"
KV_DTYPE="${KV_DTYPE:-fp8}"
MTP="${MTP:-1}"
CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-0}"
PORT="${PORT:-8000}"
VLLM="${VLLM:-vllm}"

extra=()
if [[ "$MTP" == "1" ]]; then
  extra+=(--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}')
fi

# Thinking is off by default (the agent switches it on per request through the
# qwen3.8-27b-thinking entry of models.yaml). Requests that send no sampling parameters get the
# model card's non-thinking settings: Qwen must never be run with greedy decoding.
exec "$VLLM" serve "$MODEL" \
  --served-model-name qwen3.8-27b \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_LEN" \
  --kv-cache-dtype "$KV_DTYPE" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --cpu-offload-gb "$CPU_OFFLOAD_GB" \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --limit-mm-per-prompt "{\"image\": $MAX_IMAGES, \"video\": 0}" \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --override-generation-config '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}' \
  --host 127.0.0.1 --port "$PORT" \
  "${extra[@]}"
