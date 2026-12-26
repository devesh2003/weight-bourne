#!/usr/bin/env bash
# vLLM for RL: Qwen4-35B-A3B-FP8 as "qwen4-rl-base", adapters hot-loaded by train_rl.py (POST /v1/load_lora_adapter),
# sleep/wake for one-GPU alternation (POST /sleep?level=1, /wake_up). A copy of ~/serve_qwen4.sh with:
#  - the Python frontend (VLLM_USE_RUST_FRONTEND=0): the LoRA-update and sleep routes live there
#  - LoRA rank 16 (as the SFT/RL adapters), runtime adapter loading, sleep mode, dev routes
#  - no MTP speculation (SPEC=1 turns it on): ~/serve_qwen4.sh also drops MTP whenever LoRA is on (NO_SPEC=1, "LoRA together with
#    MTP speculation is untested on this vLLM nightly"); RL needs runtime LoRA loading, so expect MTP off (slower decoding)
#  - no KV offload
#  - --logprobs-mode processed_logprobs: the logprobs vLLM returns are those of the distribution it samples from (after the
#    temperature; rollout.py sends top_p 1 / top_k -1, so = log_softmax(logits / T)), which train_rl.py compares with its own
#  - GPU_UTIL 0.56 by default (one GPU): 37 GB weights + ~7 GB KV, the rest (~35 GB) for WeightSmith's target models, each
#    attempt reserving 3.5-9.5 GB through core.gpu (H100 #2 runs its vLLM at 0.56 next to ~5-12 sandboxes the same way)
#  - MAX_LEN 65536: rollout.py stops at ~28k prompt tokens + 8192 per reply; the headroom keeps one long tool output from
#    making a request longer than the context (vLLM refuses it: a server_error, no gradient)
#   GPU=0 PORT=8100 ~/rl/serve_rl.sh                        one machine, one GPU (GPU_UTIL 0.56)
#   GPU=1 GPU_UTIL=0.90 ~/rl/serve_rl.sh                    vLLM alone on GPU 1 (2gpu mode: attempts + trainer on GPU 0)
set -uo pipefail
export VLLM_USE_RUST_FRONTEND=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
PORT=${PORT:-8100}; GPU_UTIL=${GPU_UTIL:-0.56}; MAX_LEN=${MAX_LEN:-65536}
EXTRA=(); [ "${SPEC:-0}" = 1 ] && EXTRA+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
exec ~/vllm_env/bin/vllm serve ~/models/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-rl-base \
  --host 127.0.0.1 --port "$PORT" \
  --trust-remote-code \
  --language-model-only \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 32 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --generation-config auto \
  --enable-lora --max-lora-rank 16 --max-loras 2 --lora-target-modules qkv_proj o_proj in_proj_qkvz out_proj \
  --enable-sleep-mode \
  --logprobs-mode processed_logprobs \
  --disable-log-requests \
  "${EXTRA[@]}"
