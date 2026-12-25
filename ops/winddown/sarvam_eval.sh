#!/bin/bash
# #2: the 100-fault WeightSmith eval on Sarvam token-factory models (effort high), 4 workers each, + one retry pass. Log ~/queue.log
source ~/qlib.sh; set -uo pipefail
export WS_EVAL_URL=https://api.sarvam.ai/v2/chat/completions WS_EVAL_KEYFILE=~/.sarvam_key
M="deepseekv4.1-flash-1214 glm5.3 glm5.3-flash"
sv(){ local m=$1; log "Sarvam fault eval $m"; (cd ~/weightsmith_qwen/ds && for p in 1 2; do ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$m" --effort high --workers 4 >> ~/ckpt_eval/eval_$m.log 2>&1; done)
  log "$m SARVAM_EVAL_DONE: $(ls ~/ckpt_eval/runs/$m | wc -l) records"; }
for m in $M; do sv $m & done; wait
python3 ~/ckpt_eval/score.py qwen4-35b-a3b $M > ~/ckpt_eval/sarvam_score.txt 2>&1; touch ~/q_sarvam_done; log "SARVAM_DONE (~/ckpt_eval/sarvam_score.txt)"
