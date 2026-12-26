#!/bin/bash
# #1, after its queue and pack h1f: the 100-fault eval on the Qwen4 base model with thinking on (effort high), saved as
# ~/ckpt_eval/runs/qwen4-35b-a3b-think, compared with the thinking-off base run; then pack h1g. Log ~/queue.log
source ~/qlib.sh; set -uo pipefail; log "think1 waits for #1's queue"
until grep -q "h1f packed" ~/queue.log; do sleep 120; done
[ -d ~/ckpt_eval/runs/qwen4-35b-a3b ] || { log "think1: no thinking-off base records on #1"; }
serve "" 0.56 qwen4-35b-a3b || exit 1
log "fault eval qwen4-35b-a3b, thinking high"
(cd ~/weightsmith_qwen/ds && for p in 1 2; do ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm qwen4-35b-a3b --name qwen4-35b-a3b-think --effort high --workers 16 >> ~/ckpt_eval/eval_qwen4-think.log 2>&1; done)
log "qwen4-35b-a3b-think EVAL_DONE: $(ls ~/ckpt_eval/runs/qwen4-35b-a3b-think | wc -l) records"
tmux kill-session -t =qwen4 2>/dev/null
python3 ~/ckpt_eval/score.py qwen4-35b-a3b qwen4-35b-a3b-think > ~/ckpt_eval/think_score.txt 2>&1
log "THINK_DONE (~/ckpt_eval/think_score.txt)"; bash ~/pack.sh h1g; log "h1g packed"
