#!/usr/bin/env bash
# SFT v2 on one H100, end to end: build the data -> data gate -> train -> probe checkpoints on behaviour + repairs -> pick.
#   bash ~/sft2/run_sft2.sh            (episodes from gen_recovery.py in ~/sft2/gen*/eps; resumable stage by stage)
# Differences from v1, each for a measured failure (see docs/postmortem-sft-v1.md):
#   data   v1 + repeated-failure contexts + the base model correcting v1 checkpoints + its own repairs; gate must pass
#   recipe 1 epoch at LR 5e-5 (v1: 2 at 1e-4; loops were already at 46% after 100 examples), MAX_LEN 32768 for long attempts
#   pick   by repair rate AND behaviour on a probe of the eval's select half, never by validation loss alone
set -euo pipefail
D=~/sft2; O=$D/out; mark() { touch $D/$1.done; }; done_() { [ -f $D/$1.done ]; }
log() { echo "$(date -u +%H:%M) $*" | tee -a $D/run.log; }
export MAX_LEN=${MAX_LEN:-32768}

if ! done_ data; then
  python3 $D/build_sft2.py --gen $D/gen*/eps --out $D/data | tee $D/build.log
  python3 $D/audit_data.py $D/data/train.jsonl --max-tokens $MAX_LEN | tee $D/audit.log || { log "data gate FAILED: not training (see $D/audit.log)"; exit 1; }
  ( cd ~/train && HF_HUB_OFFLINE=1 env/bin/python $D/check_format.py $D/data/train.jsonl ) | tee -a $D/audit.log || { log "format check FAILED: training and eval render differently"; exit 1; }
  log "data gate passed: $(python3 -c "import json;print(json.load(open('$D/data/stats.json'))['train_by_source'])")"; mark data
fi

stop_vllm() { tmux kill-session -t qwen4 2>/dev/null || true
  for i in $(seq 100); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && return 0; sleep 3; done
  log "GPU still busy after 5 min"; exit 1; }

if ! done_ train; then
  stop_vllm
  ( cd ~/train && TRAIN=$D/data/train.jsonl VALID=$D/data/validation.jsonl OUT=$O EPOCHS=${EPOCHS:-1} LR=${LR:-5e-5} LOG=$D/train.log ./run_train.sh )
  while tmux has-session -t train 2>/dev/null; do sleep 30; done
  ls $O/adapters/ckpt-* >/dev/null || { log "training produced no adapters (see $D/train.log)"; exit 1; }
  log "trained: $(ls $O/adapters | tr '\n' ' ')"; mark train
fi

# v2 adapters are served and scored as ckpt-v2-NNNN, so they never mix with v1's ckpt-NNNN records
mkdir -p $D/serve; for a in $O/adapters/ckpt-*; do ln -sfn $a $D/serve/ckpt-v2-${a##*-}; done
all=($(ls $D/serve)); n=${#all[@]}
PROBE=($(printf '%s\n' "${all[@]}" | awk -v n=$n 'NR==int(n/4) || NR==int(n/2) || NR==int(3*n/4) || NR==n' | sort -u))
if ! done_ probe; then
  stop_vllm
  tmux new-session -d -s qwen4 "LORA_DIR=$D/serve MAX_LEN=131072 GPU_UTIL=${VLLM_UTIL:-0.56} bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve.log'"
  for i in $(seq 180); do curl -sf 127.0.0.1:8000/v1/models >/dev/null && break; tmux has-session -t qwen4 || { log "vLLM died"; exit 1; }; sleep 10; done
  cd ~/weightsmith_qwen/ds
  ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm qwen4-35b-a3b --workers 12 --probe 2   # base: already done in the full eval, fills gaps
  set -- "${PROBE[@]}"
  while [ $# -gt 0 ]; do               # two checkpoints at a time, 6 workers each
    ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$1" --workers 6 --probe 2 &
    [ $# -gt 1 ] && ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$2" --workers 6 --probe 2 &
    wait; shift; [ $# -gt 0 ] && shift
  done
  mark probe
fi
python3 ~/ckpt_eval/score.py qwen4-35b-a3b "${PROBE[@]}" | tee $D/probe.txt
log "probe done: $D/probe.txt. Pick by A+B repair rate with behaviour no worse than the base model (stuck, err>err)."
