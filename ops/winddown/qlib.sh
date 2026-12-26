# shared helpers for the 26 Dec overnight queue (WeightBench + fault evals). Log: ~/queue.log
R2="ssh -i $HOME/.ssh/rl2_ed25519 -o ConnectTimeout=30 -o ServerAliveInterval=15 ubuntu@${H2:?set H2 to #2's address}"
WBD=${WBD:-$HOME/weightbench}
log(){ echo "$(date -u +%FT%TZ) $*" | tee -a ~/queue.log; }
gpu_free(){ for i in $(seq 120); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0; sleep 5; done
  log "GPU still busy after 10 min:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >> ~/queue.log; }
clean_res(){ cd /dev/shm/ds_gpu_reservations 2>/dev/null && for f in peak_* wait_* [0-9]*; do [ -e "$f" ] || continue; p=${f#*_}; [ -e /proc/$p ] || rm -f "$f"; done; cd ~; }
serve(){ local dir=$1 util=$2; shift 2; tmux kill-session -t =qwen4 2>/dev/null; gpu_free; clean_res
  tmux new-session -d -s qwen4 "LORA_DIR=$dir GPU_UTIL=$util bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve_queue.log'"
  for i in $(seq 180); do curl -sf 127.0.0.1:8000/v1/models >/dev/null && break; tmux has-session -t =qwen4 || { log "vLLM died"; return 1; }; sleep 10; done
  for m in "$@"; do curl -sf 127.0.0.1:8000/v1/models | grep -q "\"$m\"" || { log "$m not served"; return 1; }; done; log "vLLM up (util $util): $*"; }
ev(){ local m=$1 w=$2; [ -e ~/ckpt_eval/runs/$m ] && { log "runs/$m exists: skipping"; return; }
  log "fault eval $m"; (cd ~/weightsmith_qwen/ds && ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$m" --workers $w >> ~/ckpt_eval/eval_$m.log 2>&1
  echo retry >> ~/ckpt_eval/eval_$m.log; ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$m" --workers $w >> ~/ckpt_eval/eval_$m.log 2>&1)
  log "$m EVAL_DONE: $(ls ~/ckpt_eval/runs/$m | wc -l) records"; }
wb(){ local m=$1; log "WeightBench $m starts"
  (cd $WBD && SARVAM_API_KEY=local SKIP_KEY_CHECK=1 WB_LIMIT_MODELS=32 WB_LIMIT_LM=6 WB_LIMIT_GPU=2 WB_LIMIT_FLOORS=2 \
   bash sarvam-agent/run_server.sh --models "$m" --effort high --rpm 100000 --allow-port 8000 --only '*' \
   --agent-args "--base-url http://127.0.0.1:8000/v1 --max-context 220000" > ~/wb_$m.out 2>&1)
  log "WeightBench $m done: $(ls -d $WBD/weightbench-oss/runs/*__cmd-${m}__* 2>/dev/null | wc -l) runs"; }
collect(){ mkdir -p ~/wb_results; for m in "$@"; do rsync -a --max-size=200M $WBD/weightbench-oss/runs/*__cmd-${m}__* ~/wb_results/ 2>/dev/null
  cp ~/wb_$m.out ~/wb_results/ 2>/dev/null; done; (cd $WBD && weightbench-oss/.venv/bin/python sarvam-agent/show_scores.py weightbench-oss/runs "$@" > ~/wb_results/scores_${1}.txt 2>&1); }
rl_over(){ grep -qE "finished at step 32|giving up" ~/rl_sft/out/watch.log 2>/dev/null || ! tmux has-session -t =rlsftwatch 2>/dev/null; }
