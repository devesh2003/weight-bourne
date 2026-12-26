#!/usr/bin/env bash
# After SFT, from the adapter START_ADAPTER: self-play -> keep the good episodes -> SFT on them -> eval -> RLVR.
# Run in tmux on the machine that trained:
#   tmux new -d -s pipeline 'START_ADAPTER=~/sft3/v3/out/adapters/ckpt-NNNN bash ~/rl/pipeline.sh 2>&1 | tee -a ~/rl/out/pipeline.log'
# Every stage leaves $O/<stage>.done, so running it again continues after the last finished stage. $O is one folder per
# start adapter (~/rl/out/<hash of its path>): markers and RL state from an earlier run (e.g. SFT v1) are never picked up.
set -euo pipefail
START_ADAPTER=${START_ADAPTER:-}; START_ADAPTER=${START_ADAPTER/#\~/$HOME}
[ -n "$START_ADAPTER" ] || { echo "set START_ADAPTER to the SFT adapter to start from, e.g. ~/sft3/v3/out/adapters/ckpt-NNNN"; exit 1; }
[ -f "$START_ADAPTER/adapter_model.safetensors" ] || { echo "START_ADAPTER=$START_ADAPTER: no adapter_model.safetensors there"; exit 1; }
START_ADAPTER=$(readlink -f "$START_ADAPTER"); TAG=$(printf %s "$START_ADAPTER" | md5sum | cut -c1-8)
EPISODES=${EPISODES:-2000}        # self-play episodes
PILOT=${PILOT:-60}                # first this many; the full run only if some proposed fault was verified or some solver repaired one
WORKERS=${WORKERS:-12}            # parallel WeightSmith sandboxes (production used 12 on one H100)
O=${PIPE_OUT:-~/rl/out/$TAG}; mkdir -p $O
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

# 1-2. the start adapter is picked by hand (START_ADAPTER), not by a checkpoint sweep: eval_ckpts.sh only sweeps SFT v1's
#      ~/train/out/adapters. Served names carry $TAG, so eval results (~/ckpt_eval/runs/<name>) never mix start adapters.
log "start adapter: $START_ADAPTER (outputs in $O)"
while tmux has-session -t train 2>/dev/null; do log "waiting for SFT"; sleep 300; done
BEST=$START_ADAPTER; SP_LLM=ckpt-start-$TAG; SELF=ckpt-selfplay-$TAG; SP_DIR=$O/serve   # serve_qwen4.sh serves ckpt-* folders
mkdir -p $SP_DIR && ln -sfn $BEST $SP_DIR/$SP_LLM

# 3. self-play with the start adapter as both proposer and solver. A pilot first: if nothing in it was verified and repaired, the
#    full run would burn hours for nothing, so skip to RLVR from the start adapter (marker skip_selfplay).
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
    log "self-play pilot found nothing to learn from: skipping self-play SFT, RLVR starts from the start adapter"; touch $O/skip_selfplay
  fi
  mark selfplay; }
skip() { [ -f $O/skip_selfplay ]; }

# 4. keep only the good episodes (repaired, verified, not in the eval set, at most 3 per fault)
done_ filter || skip || { python3 ~/rl/filter_selfplay.py --episodes $O/selfplay/episodes.jsonl --out $O/selfplay_sft \
  || { log "too few good episodes for self-play SFT: skipping to RLVR"; touch $O/skip_selfplay; }; mark filter; }

# 5. SFT on them, starting from the start adapter (same script, same validation set). 1 epoch at LR 5e-5, not the default
#    2 x 1e-4: SFT on the model's own samples at 3 epochs collapsed into verbatim repetition
done_ sft2 || skip || {
  stop_vllm
  cd ~/train && TRAIN=$O/selfplay_sft/train.jsonl OUT=$O/sft2 INIT_ADAPTER=$BEST EPOCHS=1 LR=5e-5 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 env/bin/python train_qwen4.py
  mark sft2; }

# 6. evaluate the expert-iteration adapter and the start adapter on the same eval set (ws_eval skips finished attempts)
done_ eval_sft2 || skip || {
  LAST=$(ls -d $O/sft2/adapters/ckpt-* | sort | tail -1)
  ln -sfn $LAST $SP_DIR/$SELF
  serve $SP_DIR
  cd ~/weightsmith_qwen/ds
  for m in $SP_LLM $SELF; do ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm $m --workers $WORKERS; done
  python3 ~/ckpt_eval/score.py qwen4-35b-a3b $SP_LLM $SELF | tee $O/eval_sft2.txt
  mark eval_sft2; }

# 7. RLVR (GRPO) from whichever is better on the eval set: the self-play adapter or the start adapter. The KL reference
#    (train_rl.py RL_KL_BETA) is this same adapter.
done_ rl || {
  START=sft; INIT=$BEST
  if ! skip && [ "$(python3 ~/ckpt_eval/score.py --best $SP_LLM $SELF)" = $SELF ]; then START=selfplay; INIT=$(readlink -f $SP_DIR/$SELF); fi
  log "RLVR starts from the $START adapter: $INIT"
  stop_vllm     # RL has its own server: LoRA hot-loading, sleep/wake between rollouts and updates, on :8100
  # 0.56 as above: in 1gpu mode the rollouts' target models share GPU 0 with vLLM
  tmux new-session -d -s qwen4 "GPU=0 PORT=8100 GPU_UTIL=${VLLM_UTIL:-0.56} bash -lc '~/rl/serve_rl.sh 2>&1 | tee -a ~/rl/out/serve_rl.log'"
  wait_up 8100
  cd ~/rl && RL_OUT=$O/rl ~/train/env/bin/python ~/rl/train_rl.py run --init-adapter "$INIT" ${RL_ARGS:-}
  mark rl; }
log "pipeline finished"
