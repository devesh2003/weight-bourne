#!/usr/bin/env bash
# After SFT: checkpoint eval -> pick the best adapter -> self-play -> keep the good episodes -> SFT on them -> eval -> RLVR.
# Run in tmux on the machine that trained:   tmux new -d -s pipeline 'bash ~/rl/pipeline.sh 2>&1 | tee -a ~/rl/out/pipeline.log'
# Every stage leaves ~/rl/out/<stage>.done, so running it again continues after the last finished stage.
set -euo pipefail
EPISODES=${EPISODES:-2000}        # self-play episodes
WORKERS=${WORKERS:-12}            # parallel WeightSmith sandboxes (production used 12 on one H100)
O=~/rl/out; mkdir -p $O
log() { echo "$(date -u +%H:%M) $*"; }
done_() { [ -f $O/$1.done ]; }
mark() { touch $O/$1.done; log "stage $1 done"; }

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
  tmux new-session -d -s qwen4 "LORA_DIR=$1 GPU_UTIL=0.70 bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve.log'"
  wait_up 8000
}

# 1. SFT must be finished, then its checkpoints evaluated (eval_ckpts.sh screens a fault set the model never trained on)
while tmux has-session -t train 2>/dev/null; do log "waiting for SFT"; sleep 300; done
done_ eval_sft || { ~/ckpt_eval/eval_ckpts.sh; mark eval_sft; }

# 2. best SFT adapter: highest repair rate on the eval set, ties broken by lower validation loss
done_ pick || {
  ~/weightsmith_qwen/env/bin/python - <<'PY' > $O/best_sft.txt
import json, os
R, M = os.path.expanduser("~/ckpt_eval/runs"), os.path.expanduser("~/train/out/metrics.jsonl")
loss = {f"ckpt-{r['examples_seen']:04d}": r["val_loss"] for r in map(json.loads, open(M)) if r["step"]}
def rate(n):
    recs = [json.load(open(f"{R}/{n}/{f}")) for f in os.listdir(f"{R}/{n}") if f.endswith(".json")]
    recs = [r for r in recs if r["outcome"] not in ("weak_fault", "crashed", "sandbox_died")]
    return sum(r["outcome"] == "kept" for r in recs) / max(1, len(recs))
cands = [n for n in os.listdir(R) if n.startswith("ckpt-") and n in loss]
print(max(cands, key=lambda n: (rate(n), -loss[n])))
PY
  log "best SFT adapter: $(cat $O/best_sft.txt)"; mark pick; }
BEST=~/train/out/adapters/$(cat $O/best_sft.txt)
mkdir -p $O/serve_best && ln -sfn $BEST $O/serve_best/ckpt-best

# 3. self-play with the best adapter as both proposer and solver
done_ selfplay || {
  serve $O/serve_best
  cd ~/weightsmith_qwen/ds && ../env/bin/python ~/rl/selfplay.py --episodes $EPISODES --llm ckpt-best --workers $WORKERS --out $O/selfplay
  mark selfplay; }

# 4. keep only the good episodes (repaired, verified, not in the eval set, at most 3 per fault)
done_ filter || { python3 ~/rl/filter_selfplay.py --episodes $O/selfplay/episodes.jsonl --out $O/selfplay_sft; mark filter; }

# 5. SFT on them, starting from the best adapter (same script and recipe, 1 epoch, same validation set)
done_ sft2 || {
  stop_vllm
  cd ~/train && TRAIN=$O/selfplay_sft/train.jsonl OUT=$O/sft2 INIT_ADAPTER=$BEST EPOCHS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 env/bin/python train_qwen4.py
  mark sft2; }

# 6. evaluate the expert-iteration adapter on the same eval set as the SFT checkpoints
done_ eval_sft2 || {
  LAST=$(ls -d $O/sft2/adapters/ckpt-* | sort | tail -1)
  mkdir -p $O/serve_sft2 && ln -sfn $LAST $O/serve_sft2/ckpt-selfplay
  serve $O/serve_sft2
  cd ~/weightsmith_qwen/ds && ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm ckpt-selfplay --workers $WORKERS
  ../env/bin/python ~/ckpt_eval/ws_eval.py summary qwen4-35b-a3b $(cat $O/best_sft.txt) ckpt-selfplay | tee $O/eval_sft2.txt
  mark eval_sft2; }

# 7. RLVR (GRPO) from whichever is better on the eval set: the self-play adapter or the best SFT adapter
done_ rl || {
  START=$(cd ~/weightsmith_qwen/ds && ../env/bin/python - "$(cat $O/best_sft.txt)" <<'PY'
import json, os, sys
R = os.path.expanduser("~/ckpt_eval/runs")
def rate(n):
    recs = [json.load(open(f"{R}/{n}/{f}")) for f in os.listdir(f"{R}/{n}") if f.endswith(".json")]
    recs = [r for r in recs if r["outcome"] not in ("weak_fault", "crashed", "sandbox_died")]
    return sum(r["outcome"] == "kept" for r in recs) / max(1, len(recs))
print("selfplay" if rate("ckpt-selfplay") > rate(sys.argv[1]) else "sft")
PY
)
  INIT=$([ "$START" = selfplay ] && readlink -f $O/serve_sft2/ckpt-selfplay || echo $BEST)
  log "RLVR starts from the $START adapter: $INIT"
  stop_vllm     # RL has its own server: LoRA hot-loading, sleep/wake between rollouts and updates, on :8100
  tmux new-session -d -s qwen4 "GPU=0 PORT=8100 GPU_UTIL=0.70 bash -lc '~/rl/serve_rl.sh 2>&1 | tee -a ~/rl/out/serve_rl.log'"
  wait_up 8100
  cd ~/rl && RL_OUT=$O/rl START_ADAPTER=$INIT ~/train/env/bin/python ~/rl/train_rl.py run --init-adapter "$INIT" ${RL_ARGS:-}
  mark rl; }
log "pipeline finished"
