#!/bin/bash
# #1: copy qwen4-35b-a3b-think records between #1 and #2 every 45 s (records are written as .tmp then renamed, so whole files only).
# Stops when #2 is done and the last records are in, or when #1's think1b has logged THINK_DONE (then #1 has rerun anything missing itself).
source ~/qlib.sh; R=ckpt_eval/runs/qwen4-35b-a3b-think; E="ssh -i $HOME/.ssh/rl2_ed25519 -o ConnectTimeout=30"; H=$(echo "$R2" | grep -oE "ubuntu@[0-9.]+")
log "thinksync: syncing $R with #2"
while true; do
  grep -q THINK_DONE ~/queue.log && { log "thinksync: #1 finished first; stopped"; break; }
  rsync -au --exclude '*.tmp' -e "$E" "$H:$R/" ~/$R/ 2>/dev/null
  rsync -au --exclude '*.tmp' -e "$E" ~/$R/ "$H:$R/" 2>/dev/null
  if $R2 'test -f ~/q_think2_done' 2>/dev/null; then rsync -au --exclude '*.tmp' -e "$E" "$H:$R/" ~/$R/; log "thinksync: #2 done; last records pulled ($(ls ~/$R | grep -c json) here)"; break; fi
  sleep 45
done
