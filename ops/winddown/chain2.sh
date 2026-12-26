#!/bin/bash
# #2 queue: wait for #1's signal that RL ended -> fault eval v3+RL step 32 -> WeightBench SFT v3 ckpt-0248 -> archive pack h2f
source ~/qlib.sh; set -uo pipefail; log "chain2 waits for RL"
until [ -f ~/q_rl_over ]; do sleep 60; done; sleep 60
for p in $(pgrep -f "vllm serve"); do kill $p; done; sleep 30; for p in $(pgrep -f "vllm serve"); do kill -9 $p; done
log "RL over; RL vLLM stopped"
D=~/qserve_ev; mkdir -p $D; ln -sfn ~/xfer/ckpt-v3rl-0032 $D/ckpt-v3rl-0032
serve $D 0.56 ckpt-v3rl-0032 && ev ckpt-v3rl-0032 16; touch ~/q_eval32_done
until [ -f ~/weightbench/.copy_done ]; do sleep 60; done
D=~/qserve_wb; mkdir -p $D; ln -sfn ~/xfer/ckpt-v3-0248 $D/ckpt-v3-0248
serve $D 0.82 ckpt-v3-0248 && wb ckpt-v3-0248
tmux kill-session -t =qwen4 2>/dev/null
collect ckpt-v3-0248; log "QUEUE2_DONE"; bash ~/pack.sh h2f; log "h2f packed"
