#!/bin/bash
# on #1, now: send v3+RL adapters 8/16/24, SFT v3 ckpt-0248 (adapter + its fault-eval records) and WeightBench to #2 (no optimizer files, no old runs)
source ~/qlib.sh; set -o pipefail
$R2 'test -e ~/weightbench && echo EXISTS' | grep -q EXISTS && { log "relay: #2 already has ~/weightbench, stopping"; exit 1; }
cd ~ && tar cf - --exclude=optimizer.pt --transform 's,rl_sft/out/pilot/adapters/step-,xfer/ckpt-v3rl-,;s,sft3/v3/out/adapters/ckpt-0248,xfer/ckpt-v3-0248,;s,ckpt_eval/runs/ckpt-v3-0248,xfer/runs-ckpt-v3-0248,' \
  rl_sft/out/pilot/adapters/step-0008 rl_sft/out/pilot/adapters/step-0016 rl_sft/out/pilot/adapters/step-0024 sft3/v3/out/adapters/ckpt-0248 ckpt_eval/runs/ckpt-v3-0248 \
  | $R2 'tar xf - -C ~ && touch ~/xfer/.adapters_done' && log "relay: adapters on #2"
cd ~/weightbench && tar cf - --exclude=./weightbench-oss/runs --exclude=./weightbench-oss/artifacts --exclude=./unfinished-runs . | $R2 'mkdir -p ~/weightbench && tar xf - -C ~/weightbench' || { log "relay: wb base failed"; exit 1; }
cd ~/weightbench/weightbench-oss/artifacts && ls | xargs -P 6 -I{} bash -c "tar cf - '{}' | $R2 'mkdir -p ~/weightbench/weightbench-oss/artifacts && tar xf - -C ~/weightbench/weightbench-oss/artifacts' || echo FAIL {}" > /tmp/relay_art.txt
grep -q FAIL /tmp/relay_art.txt && { log "relay: artifact copy failed: $(cat /tmp/relay_art.txt)"; exit 1; }
cd ~/weightbench/weightbench-oss/runs && tar cf - *__baseline__* *__reference__* | $R2 'mkdir -p ~/weightbench/weightbench-oss/runs && tar xf - -C ~/weightbench/weightbench-oss/runs' || { log "relay: floor runs failed"; exit 1; }
want=$(cd ~/weightbench && find . -path ./weightbench-oss/runs -prune -o -path ./unfinished-runs -prune -o -type f -print | wc -l)
got=$($R2 'cd ~/weightbench && find . -path ./weightbench-oss/runs -prune -o -path ./unfinished-runs -prune -o -type f -print | wc -l')
[ "$want" = "$got" ] && $R2 'touch ~/weightbench/.copy_done' && log "relay: WeightBench on #2 ($got files)" || log "relay: file count mismatch $want vs $got"
