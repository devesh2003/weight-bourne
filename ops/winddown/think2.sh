#!/bin/bash
# #2: second machine on the thinking-on base fault eval (qwen4-35b-a3b-think), started from the other end of the job list
# (~/ckpt_eval/reverse). #1's thinksync.sh copies records both ways, so neither machine repeats a finished attempt.
# Served exactly as on #1: base, no MTP, util 0.56. Ends with ~/q_think2_done.
source ~/qlib.sh; set -uo pipefail; log "think2: helping #1 with the thinking-on base eval"
touch ~/ckpt_eval/reverse; mkdir -p ~/ckpt_eval/runs/qwen4-35b-a3b-think
tmux kill-session -t =qwen4 2>/dev/null; gpu_free; clean_res
tmux new-session -d -s qwen4 "NO_SPEC=1 LORA_DIR= GPU_UTIL=0.56 bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve_queue.log'"
for i in $(seq 180); do curl -sf 127.0.0.1:8000/v1/models | grep -q '"qwen4-35b-a3b"' && break; tmux has-session -t =qwen4 || { log "think2: vLLM died"; exit 1; }; sleep 10; done
log "think2: vLLM up (util 0.56, no MTP)"; sleep 90   # let the first sync bring #1's records over
(cd ~/weightsmith_qwen/ds && for p in 1 2; do ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm qwen4-35b-a3b --name qwen4-35b-a3b-think --effort high --workers 16 >> ~/ckpt_eval/eval_qwen4-think.log 2>&1; done)
tmux kill-session -t =qwen4 2>/dev/null; touch ~/q_think2_done; log "think2: done, $(ls ~/ckpt_eval/runs/qwen4-35b-a3b-think | grep -c json) records here"
