#!/usr/bin/env bash
# After SFT: checkpoint eval -> pick the best adapter -> self-play -> keep the good episodes -> SFT on them -> eval -> RLVR.
# Run in tmux on the machine that trained:   tmux new -d -s pipeline 'bash ~/rl/pipeline.sh 2>&1 | tee -a ~/rl/out/pipeline.log'
# Every stage leaves ~/rl/out/<stage>.done, so running it again continues after the last finished stage.
set -euo pipefail
EPISODES=${EPISODES:-2000}        # self-play episodes
PILOT=${PILOT:-60}                # first this many; the full run only if some proposed fault was verified or some solver repaired one
WORKERS=${WORKERS:-12}            # parallel WeightSmith sandboxes (production used 12 on one H100)
O=~/rl/out; mkdir -p $O
log() { echo "$(date -u +%H:%M) $*"; }
done_() { [ -f $O/$1.done ]; }
mark() { touch $O/$1.done; log "stage $1 done"; }

# vLLM gets 0.56 of the GPU: 37 GB weights + ~7 GB KV (12 agents x 30k tokens need ~3 GB); the rest holds the target models
stop_vllm() {   # stop our vLLM and wait (at most 5 min) until the GPU is empty
  tmux kill-session -t qwen4 2>/dev/null || true; pkill -f '[v]llm serve' 2>/dev/null || true
  for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0; sleep 5; done
  log "GPU still busy after 5 min:"; nvidia-smi; exit 1
}
wait_up() {     # $1 port: wait (at most 30 min) until vLLM answers; stop if it died
  for i in $(seq 180); do curl -sf 127.0.0.1:$1/v1/models >/dev/null && return 0
    tmux has-session -t qwen4 2>/dev/null || { log "vLLM died: see the end of its log"; exit 1; }; sleep 10; done
  log "vLLM not up after 30 min"; exit 1
}
serve() {   # serve the base model plus every adapter folder in $1 on :8000
  stop_vllm
  tmux new-session -d -s qwen4 "LORA_DIR=$1 MAX_LEN=131072 GPU_UTIL=${VLLM_UTIL:-0.56} bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve.log'"
  wait_up 8000
}

# 1. SFT must be finished, then its checkpoints evaluated (eval_ckpts.sh screens a fault set the model never trained on)
while tmux has-session -t train 2>/dev/null; do log "waiting for SFT"; sleep 300; done
done_ eval_sft || { ~/ckpt_eval/eval_ckpts.sh; mark eval_sft; }

# 2. best SFT adapter: highest A+B repair rate on the SELECTION half of the eval set, ties -> lower val loss (score.py);
#    the other half of the faults is only ever used for reporting
done_ pick || {
  # the base model competes too: if no SFT checkpoint beats it, self-play and RL start from the base model
  python3 ~/ckpt_eval/score.py --best qwen4-35b-a3b $(ls ~/ckpt_eval/runs | grep '^ckpt-[0-9]') > $O/best_sft.txt
  log "best starting point: $(cat $O/best_sft.txt)"; mark pick; }
if [ "$(cat $O/best_sft.txt)" = qwen4-35b-a3b ]; then
  BEST=""; SP_LLM=qwen4-35b-a3b; SP_DIR=""             # no adapter: serve the base model alone
else
  BEST=~/train/out/adapters/$(cat $O/best_sft.txt); SP_LLM=ckpt-best; SP_DIR=$O/serve_best
  mkdir -p $O/serve_best && ln -sfn $BEST $O/serve_best/ckpt-best
fi

# 3. self-play with the best adapter as both proposer and solver. A pilot first: if nothing in it was verified and repaired, the
#    full run would burn hours for nothing, so skip to RLVR from the best SFT adapter (marker skip_selfplay).
sp_count() { python3 - "$O/selfplay/episodes.jsonl" <<'PY'
import json, sys
v = s = 0
for l in open(sys.argv[1]) if __import__("os").path.exists(sys.argv[1]) else []:
    try: e = json.loads(l)
    except ValueError: continue
    v += e.get("role") == "proposer" and bool(e.get("verified")); s += e.get("role") == "solver" and e.get("outcome") == "kept"
print(v, s)
PY
}
done_ selfplay || {
  serve "$SP_DIR"
  cd ~/weightsmith_qwen/ds
  ../env/bin/python ~/rl/selfplay.py --episodes $PILOT --llm $SP_LLM --workers $WORKERS --out $O/selfplay
  read V S <<< "$(sp_count)"; log "self-play pilot: $V verified proposals, $S repaired solver episodes"
  if [ "$V" -ge 3 ] || [ "$S" -ge 1 ]; then
    ../env/bin/python ~/rl/selfplay.py --episodes $EPISODES --llm $SP_LLM --workers $WORKERS --out $O/selfplay
    read V S <<< "$(sp_count)"; log "self-play: $V verified proposals, $S repaired solver episodes"
  else
    log "self-play pilot found nothing to learn from: skipping self-play SFT, RLVR starts from the best SFT adapter"; touch $O/skip_selfplay
  fi
  mark selfplay; }
skip() { [ -f $O/skip_selfplay ]; }

# 4. keep only the good episodes (repaired, verified, not in the eval set, at most 3 per fault)
done_ filter || skip || { python3 ~/rl/filter_selfplay.py --episodes $O/selfplay/episodes.jsonl --out $O/selfplay_sft \
  || { log "too few good episodes for self-play SFT: skipping to RLVR"; touch $O/skip_selfplay; }; mark filter; }

# 5. SFT on them, starting from the best adapter (same script and recipe, 1 epoch, same validation set)
done_ sft2 || skip || {
  stop_vllm
  cd ~/train && TRAIN=$O/selfplay_sft/train.jsonl OUT=$O/sft2 INIT_ADAPTER=$BEST EPOCHS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 env/bin/python train_qwen4.py
  mark sft2; }

# 6. evaluate the expert-iteration adapter on the same eval set as the SFT checkpoints
done_ eval_sft2 || skip || {
  LAST=$(ls -d $O/sft2/adapters/ckpt-* | sort | tail -1)
  mkdir -p $O/serve_sft2 && ln -sfn $LAST $O/serve_sft2/ckpt-selfplay
  serve $O/serve_sft2
  cd ~/weightsmith_qwen/ds && ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm ckpt-selfplay --workers $WORKERS
  python3 ~/ckpt_eval/score.py qwen4-35b-a3b $(cat $O/best_sft.txt) ckpt-selfplay | tee $O/eval_sft2.txt
  mark eval_sft2; }

# 7. RLVR (GRPO) from whichever is better on the eval set: the self-play adapter or the best SFT adapter
done_ rl || {
  START=sft
  if ! skip && [ "$(python3 ~/ckpt_eval/score.py --best "$(cat $O/best_sft.txt)" ckpt-selfplay)" = ckpt-selfplay ]; then START=selfplay; fi
  INIT=$([ "$START" = selfplay ] && readlink -f $O/serve_sft2/ckpt-selfplay || echo $BEST)
  log "RLVR starts from the $START adapter: ${INIT:-none (base model)}"
  stop_vllm     # RL has its own server: LoRA hot-loading, sleep/wake between rollouts and updates, on :8100
  tmux new-session -d -s qwen4 "GPU=0 PORT=8100 GPU_UTIL=0.70 bash -lc '~/rl/serve_rl.sh 2>&1 | tee -a ~/rl/out/serve_rl.log'"
  wait_up 8100
  cd ~/rl && RL_OUT=$O/rl START_ADAPTER=$INIT ~/train/env/bin/python ~/rl/train_rl.py run ${INIT:+--init-adapter "$INIT"} ${RL_ARGS:-}
  mark rl; }
log "pipeline finished"
