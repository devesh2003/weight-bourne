#!/bin/bash
# #3 queue (started 26 Dec ~2 a.m. IST): fault evals v3+RL steps 8/16/24 -> WeightBench plain RL step 32 -> final table -> archive pack h3f
source ~/qlib.sh; set -uo pipefail; log "chain3 starts"
until $R2 'test -f ~/xfer/.adapters_done' 2>/dev/null; do sleep 60; done
$R2 'tar cf - -C ~ xfer' | tar xf - -C ~ && log "adapters pulled from #2: $(ls ~/xfer | tr '\n' ' ')"
mkdir -p ~/ckpt_eval/runs; [ -e ~/ckpt_eval/runs/ckpt-v3-0248 ] || cp -r ~/xfer/runs-ckpt-v3-0248 ~/ckpt_eval/runs/ckpt-v3-0248
D=~/qserve_ev; mkdir -p $D; for s in 0008 0016 0024; do ln -sfn ~/xfer/ckpt-v3rl-$s $D/ckpt-v3rl-$s; done
serve $D 0.56 ckpt-v3rl-0008 ckpt-v3rl-0016 ckpt-v3rl-0024 || exit 1
ev ckpt-v3rl-0008 9 & ev ckpt-v3rl-0016 9 & ev ckpt-v3rl-0024 9 & wait
log "waiting for the WeightBench copy"
until $R2 'test -f ~/weightbench/.copy_done' 2>/dev/null; do sleep 60; done
[ -e ~/weightbench ] && { log "~/weightbench already on #3: not overwriting"; } || { $R2 'tar cf - -C ~ weightbench' | tar xf - -C ~ && log "WeightBench pulled from #2 ($(find ~/weightbench -type f | wc -l) files)"; }
D=~/qserve_wb; mkdir -p $D; ln -sfn ~/rl/out/pilot/adapters/step-0032 $D/ckpt-rl-0032
serve $D 0.82 ckpt-rl-0032 && wb ckpt-rl-0032
tmux kill-session -t =qwen4 2>/dev/null
log "waiting for #2's v3+RL step-32 fault eval"
for i in $(seq 720); do $R2 'test -f ~/q_eval32_done' 2>/dev/null && break; sleep 60; done
$R2 'tar cf - -C ~/ckpt_eval/runs ckpt-v3rl-0032' | tar xf - -C ~/ckpt_eval/runs 2>/dev/null
M="qwen4-35b-a3b ckpt-v3-0248 ckpt-v3rl-0008 ckpt-v3rl-0016 ckpt-v3rl-0024 ckpt-v3rl-0032 ckpt-rl-0016 ckpt-rl-0032"
python3 ~/ckpt_eval/score.py $M > ~/rl/out/evalv3rl_score.txt 2>&1; python3 ~/compare4.py $M > ~/rl/out/evalv3rl_compare.txt 2>&1
log "fault-eval table: ~/rl/out/evalv3rl_compare.txt"
collect ckpt-rl-0032; log "QUEUE3_DONE"; bash ~/pack.sh h3f; log "h3f packed"
