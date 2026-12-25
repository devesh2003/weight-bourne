#!/bin/bash
# #1 queue: wait for RL from SFT v3 -> send step-32 adapter to #2 and signal it -> WeightBench v3+RL step 32 -> archive pack h1f
WBD=$HOME/wb_q; source ~/qlib.sh; set -uo pipefail
# ~/weightbench stays read-only: run in a local copy without the old model runs
if [ ! -f $WBD/.copy_done ]; then mkdir -p $WBD && (cd ~/weightbench && tar cf - --exclude=./weightbench-oss/runs --exclude=./unfinished-runs .) | tar xf - -C $WBD
  mkdir -p $WBD/weightbench-oss/runs && (cd ~/weightbench/weightbench-oss/runs && tar cf - *__baseline__* *__reference__*) | tar xf - -C $WBD/weightbench-oss/runs && touch $WBD/.copy_done; log "local WeightBench copy ~/wb_q ready"; fi
log "chain1 waits for RL"
until rl_over; do sleep 120; done; while pgrep -f "[t]rain_rl.py run" >/dev/null; do sleep 30; done
log "RL over: $(tail -1 ~/rl_sft/out/watch.log 2>/dev/null); state $(cat ~/rl_sft/out/pilot/state.json)"
st=$(python3 -c "import json;print(json.load(open('$HOME/rl_sft/out/pilot/state.json'))['policy'])")
cd ~ && tar cf - --exclude=optimizer.pt --transform "s,rl_sft/out/pilot/adapters/$st,xfer/ckpt-v3rl-0032," rl_sft/out/pilot/adapters/$st | $R2 'tar xf - -C ~ && touch ~/q_rl_over' && log "sent $st to #2 as ckpt-v3rl-0032"
tmux kill-session -t =rlsftwatch 2>/dev/null; tmux kill-session -t =rlsft 2>/dev/null; tmux kill-session -t =qwen4rl 2>/dev/null
D=~/qserve_wb; mkdir -p $D; ln -sfn ~/rl_sft/out/pilot/adapters/$st $D/ckpt-v3rl-0032
serve $D 0.82 ckpt-v3rl-0032 && wb ckpt-v3rl-0032
tmux kill-session -t =qwen4 2>/dev/null
collect ckpt-v3rl-0032; WBD=$HOME/weightbench collect qwen4-35b-a3b; log "QUEUE1_DONE"; bash ~/pack.sh h1f; log "h1f packed"
