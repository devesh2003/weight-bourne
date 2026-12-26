#!/bin/bash
# #3: resume WeightBench on plain RL step 32 (stopped at 37 of 42 for the small-model eval, which the user then scratched).
# run_server.sh skips finished runs and does the 5 left: TR02-LOOP-003/004, TR03-PAIR-001/003/005. Then collect and pack h3g.
source ~/qlib.sh; set -uo pipefail; log "chain3b: resume WeightBench ckpt-rl-0032 (37 of 42 done)"
serve ~/qserve_wb 0.82 ckpt-rl-0032 || { log "chain3b: vLLM failed"; exit 1; }
cp ~/wb_ckpt-rl-0032.out ~/wb_ckpt-rl-0032.part1.out 2>/dev/null
wb ckpt-rl-0032
tmux kill-session -t =qwen4 2>/dev/null
collect ckpt-rl-0032; log "QUEUE3B_DONE: $(grep -m1 '^mean' ~/wb_results/scores_ckpt-rl-0032.txt)"; bash ~/pack.sh h3g; log "h3g packed"
