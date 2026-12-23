#!/usr/bin/env bash
# Start (or resume) the Qwen4-35B-A3B LoRA run in tmux session "train"; log in ~/train/train.log.
# Run it only when the GPU is free (vLLM `qwen4` and the benchmark stopped): it refuses otherwise.
set -euo pipefail
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt 2000 ]; then echo "GPU busy (${used} MiB in use); stop vLLM first." >&2; exit 1; fi
if tmux has-session -t train 2>/dev/null; then echo "tmux session 'train' already exists." >&2; exit 1; fi
pass=(); for v in TRAIN VALID OUT EPOCHS LR INIT_ADAPTER MAX_LEN; do [ -n "${!v:-}" ] && pass+=(-e "$v=${!v}"); done  # overrides, see train_qwen4.py
LOG=${LOG:-~/train/train.log}
tmux new-session -d -s train "${pass[@]}" "cd ~/train && \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  env/bin/python train_qwen4.py 2>&1 | tee -a $LOG"
echo "started: tmux attach -t train   (log: $LOG, out: ${OUT:-~/train/out})"
