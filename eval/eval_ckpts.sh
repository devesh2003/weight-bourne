#!/usr/bin/env bash
# After training: serve the base model and every checkpoint adapter from one vLLM, then benchmark each on WeightSmith.
# Order is coarse to fine (base, last, middle, quarters, then the rest), so a curve shows early. Re-running skips finished attempts.
#   ~/ckpt_eval/eval_ckpts.sh            then watch: python3 ~/ckpt_eval/progress.py
#   EVERY=1 PER_CLASS=4 ~/ckpt_eval/eval_ckpts.sh   every checkpoint, 52 faults each (about 4x longer than the default)
set -euo pipefail
EVERY=${EVERY:-2}          # benchmark every 2nd checkpoint (every 200 examples) plus the last one
PER_CLASS=${PER_CLASS:-2}  # faults per class: 2 x 13 classes = 26 per checkpoint, the same 26 for every checkpoint
AD=~/train/out/adapters
tmux has-session -t train 2>/dev/null && { echo "training still running"; exit 1; }
if ! curl -sf 127.0.0.1:8000/v1/models | grep -q ckpt-; then          # (re)start vLLM with the adapters
  tmux kill-session -t qwen4 2>/dev/null || true; sleep 10
  tmux new-session -d -s qwen4 "LORA_DIR=$AD GPU_UTIL=0.70 bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve.log'"
  for i in $(seq 180); do curl -sf 127.0.0.1:8000/v1/models >/dev/null && break     # at most 30 min; stop if vLLM died
    tmux has-session -t qwen4 2>/dev/null || { echo "vLLM died: tail ~/qwen4_serve.log"; exit 1; }; sleep 10; done
  curl -sf 127.0.0.1:8000/v1/models >/dev/null || { echo "vLLM not up after 30 min"; exit 1; }
fi
ORDER=$(python3 - "$AD" "$EVERY" <<'PY'
import os, sys
c = sorted(d for d in os.listdir(sys.argv[1]) if d.startswith("ckpt-"))
c = [x for i, x in enumerate(c) if (i + 1) % int(sys.argv[2]) == 0 or i == len(c) - 1]
order, step = ["qwen4-35b-a3b", c[-1]], len(c)
while step > 1:                       # halve the gap each round: middle, quarters, eighths, ...
    step //= 2
    order += [c[i] for i in range(step - 1, len(c), max(step, 1)) if c[i] not in order]
print(" ".join(order + [x for x in c if x not in order]))
PY
)
echo "order: $ORDER"
cd ~/weightsmith_qwen/ds
[ -f ~/ckpt_eval/jobs.json ] || ../env/bin/python ~/ckpt_eval/ws_eval.py screen --per-class "$PER_CLASS" --workers 6   # fixed eval set, no SFT faults
set -- $ORDER
while [ $# -gt 0 ]; do                 # two checkpoints at a time, 6 attempt workers each (12 in all, as in production)
  ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$1" --workers 6 &
  [ $# -gt 1 ] && ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$2" --workers 6 &
  wait; shift; [ $# -gt 0 ] && shift
done
python3 ~/ckpt_eval/progress.py
