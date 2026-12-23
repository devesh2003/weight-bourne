#!/usr/bin/env bash
# Start (or resume) the Qwen4-35B-A3B LoRA run in tmux session "train"; log in ~/train/train.log.
# Run it only when the GPU is free (vLLM `qwen4` and the benchmark stopped): it refuses otherwise.
set -euo pipefail
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt 2000 ]; then echo "GPU busy (${used} MiB in use); stop vLLM first." >&2; exit 1; fi
if tmux has-session -t train 2>/dev/null; then echo "tmux session 'train' already exists." >&2; exit 1; fi
tmux new-session -d -s train "cd ~/train && \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  env/bin/python train_qwen4.py 2>&1 | tee -a ~/train/train.log"
echo "started: tmux attach -t train   (log: ~/train/train.log, checkpoints: ~/train/out/checkpoint-*)"
