#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B-FP8 on 127.0.0.1:8000 for the WeightBench agents, tuned for throughput.
# Based on the vLLM recipe for H100 (tool calling, reasoning, MTP, text only), with:
#  - flashinfer autotune left on (the recipe drops it only to start faster; on is faster for prefill)
#  - a high sequence limit and a large prefill chunk, since many agent runs share the server
#  - part of the GPU left free for the WeightBench tasks that run their own models on the GPU
#  - loopback only: the agents run on this machine
set -uo pipefail
export VLLM_USE_RUST_FRONTEND=1
GPU_UTIL=${GPU_UTIL:-0.82}
OFFLOAD_GB=${OFFLOAD_GB:-48}          # CPU RAM for evicted KV blocks, so long agent prefixes need not be recomputed; 0 = off
EXTRA=(); [ "$OFFLOAD_GB" -gt 0 ] && EXTRA=(--kv-offloading-backend native --kv-offloading-size "$OFFLOAD_GB")
LORA_DIR=${LORA_DIR:-}               # e.g. ~/train/out/adapters: also serve every ckpt-* adapter there, under its folder name
if [ -n "$LORA_DIR" ]; then
  NO_SPEC=1                          # LoRA together with MTP speculation is untested on this vLLM nightly: serve without MTP
  # LoRA only on the attention layers the adapters train: wrapping the FP8 MoE experts crashes the fused MoE LoRA kernel
  EXTRA+=(--enable-lora --max-lora-rank 16 --max-loras 4 --lora-target-modules qkv_proj o_proj in_proj_qkvz out_proj --lora-modules)
  for d in "$LORA_DIR"/ckpt-*; do EXTRA+=("$(basename "$d")=$d"); done
fi
MAX_LEN=${MAX_LEN:-300000}
[ -n "${VLLM_EXTRA:-}" ] && EXTRA+=($VLLM_EXTRA)   # e.g. VLLM_EXTRA=--enforce-eager
[ -n "${NO_SPEC:-}" ] || EXTRA+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
exec ~/vllm_env/bin/vllm serve ~/models/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  --language-model-only \
  --tensor-parallel-size 1 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 64 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --generation-config auto \
  --disable-log-requests \
  "${EXTRA[@]}"
