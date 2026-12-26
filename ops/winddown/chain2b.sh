#!/bin/bash
# #2 queue, resumed: RL already over and its vLLM stopped. Sarvam sandboxes hold ~45G of the GPU, so wait for the Sarvam eval first,
# then fault eval v3+RL step 32 -> WeightBench SFT v3 ckpt-0248 -> archive pack h2f
source ~/qlib.sh; set -uo pipefail; log "chain2b waits for the Sarvam eval (its sandboxes leave no room for vLLM)"
until [ -f ~/q_sarvam_done ]; do sleep 60; done; sleep 30
D=~/qserve_ev; mkdir -p $D; ln -sfn ~/xfer/ckpt-v3rl-0032 $D/ckpt-v3rl-0032
if serve $D 0.56 ckpt-v3rl-0032; then ev ckpt-v3rl-0032 16; touch ~/q_eval32_done; else log "step-32 eval NOT run: vLLM failed"; touch ~/q_eval32_failed; fi
until [ -f ~/weightbench/.copy_done ]; do sleep 60; done
D=~/qserve_wb; mkdir -p $D; ln -sfn ~/xfer/ckpt-v3-0248 $D/ckpt-v3-0248
serve $D 0.82 ckpt-v3-0248 && wb ckpt-v3-0248
tmux kill-session -t =qwen4 2>/dev/null
collect ckpt-v3-0248; log "QUEUE2_DONE"; bash ~/pack.sh h2f; log "h2f packed"
