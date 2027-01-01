#!/usr/bin/env bash
# vLLM for RL and adapter evals.  MODEL=DIR [PORT=8100] [GPU_UTIL=0.90] [MAX_LEN=131072] serve.sh     (VLLM_API_KEY guards /v1)
# Loopback only: the sleep and wake-up routes have no key. The LoRA modules are common.TARGETS as vLLM fuses them.
# processed_logprobs: the logprobs of the distribution the server samples from, at the request's temperature.
set -euo pipefail
export VLLM_USE_RUST_FRONTEND=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1
exec vllm serve "$MODEL" --tokenizer "$MODEL/tokenizer-compat" --served-model-name base --host 127.0.0.1 --port "${PORT:-8100}" \
  --language-model-only --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --enable-prefix-caching --enable-chunked-prefill \
  --max-model-len "${MAX_LEN:-131072}" --max-num-seqs 64 --max-num-batched-tokens 16384 --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --enable-lora --max-lora-rank 16 --max-loras 2 --lora-target-modules qkv_proj o_proj in_proj_qkvz out_proj \
  --enable-sleep-mode --logprobs-mode processed_logprobs --generation-config auto
