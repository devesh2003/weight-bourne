#!/bin/bash
# #1: rerun of think1 after its vLLM died (base + MTP at util 0.56 left 1.63 GiB KV, 2.37 needed). Serves the base without MTP
# (NO_SPEC=1, as the LoRA serves do; speculative decoding does not change outputs), then the thinking-on fault eval and pack h1g.
source ~/qlib.sh; set -uo pipefail; log "think1b: serve base without MTP at 0.56"
tmux kill-session -t =qwen4 2>/dev/null; gpu_free; clean_res
tmux new-session -d -s qwen4 "NO_SPEC=1 LORA_DIR= GPU_UTIL=0.56 bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve_queue.log'"
for i in $(seq 180); do curl -sf 127.0.0.1:8000/v1/models | grep -q '"qwen4-35b-a3b"' && break; tmux has-session -t =qwen4 || { log "think1b: vLLM died"; exit 1; }; sleep 10; done
log "vLLM up (util 0.56, no MTP): qwen4-35b-a3b"; log "fault eval qwen4-35b-a3b, thinking high"
(cd ~/weightsmith_qwen/ds && for p in 1 2; do ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm qwen4-35b-a3b --name qwen4-35b-a3b-think --effort high --workers 16 >> ~/ckpt_eval/eval_qwen4-think.log 2>&1; done)
log "qwen4-35b-a3b-think EVAL_DONE: $(ls ~/ckpt_eval/runs/qwen4-35b-a3b-think | wc -l) records"
tmux kill-session -t =qwen4 2>/dev/null
python3 ~/ckpt_eval/score.py qwen4-35b-a3b qwen4-35b-a3b-think > ~/ckpt_eval/think_score.txt 2>&1
log "THINK_DONE (~/ckpt_eval/think_score.txt)"; bash ~/pack.sh h1g; log "h1g packed"
