#!/usr/bin/env bash
# After training: serve the base model and every checkpoint adapter from one vLLM, then benchmark each on WeightSmith.
# 26 faults can't tell checkpoints apart (one fault = 4 points), so: 104 faults (8 per class) on 4 models: the base, the checkpoint
# with the lowest validation loss, the middle one and the last. Re-running skips finished attempts and retries crashed ones.
#   ~/ckpt_eval/eval_ckpts.sh            then watch: python3 ~/ckpt_eval/score.py
#   CKPTS="ckpt-0400 ckpt-1200" ~/ckpt_eval/eval_ckpts.sh     score more checkpoints on the same set afterwards
set -euo pipefail
PER_CLASS=${PER_CLASS:-8}  # faults per class: 8 x 13 = 104, the same for every model (about 1.5 h for 4 models at 12 workers)
AD=~/train/out/adapters
tmux has-session -t train 2>/dev/null && { echo "training still running"; exit 1; }
default_order() { python3 - "$AD" <<'PY'
import json, os, sys
c = sorted(d for d in os.listdir(sys.argv[1]) if d.startswith("ckpt-"))
loss = {f"ckpt-{r['examples_seen']:04d}": r["val_loss"] for r in map(json.loads, open(os.path.expanduser("~/train/out/metrics.jsonl"))) if r["step"]}
best = min((x for x in c if x in loss), key=loss.get)
print(" ".join(dict.fromkeys(["qwen4-35b-a3b", best, c[-1], c[len(c) // 2]])))
PY
}
ORDER=${CKPTS:-$(default_order)}
served() { for n in $ORDER; do curl -sf 127.0.0.1:8000/v1/models | grep -q "\"$n\"" || return 1; done; }
if ! served; then          # (re)start vLLM with the adapters
  tmux kill-session -t qwen4 2>/dev/null || true; sleep 10
  tmux new-session -d -s qwen4 "LORA_DIR=$AD GPU_UTIL=${VLLM_UTIL:-0.56} bash -lc '~/serve_qwen4.sh 2>&1 | tee -a ~/qwen4_serve.log'"
  for i in $(seq 180); do curl -sf 127.0.0.1:8000/v1/models >/dev/null && break     # at most 30 min; stop if vLLM died
    tmux has-session -t qwen4 2>/dev/null || { echo "vLLM died: tail ~/qwen4_serve.log"; exit 1; }; sleep 10; done
  curl -sf 127.0.0.1:8000/v1/models >/dev/null || { echo "vLLM not up after 30 min"; exit 1; }
fi
served || { echo "not every model in '$ORDER' is served: see ~/qwen4_serve.log (LoRA load?)"; exit 1; }
echo "order: $ORDER"
cd ~/weightsmith_qwen/ds
[ -f ~/ckpt_eval/jobs.json ] || ../env/bin/python ~/ckpt_eval/ws_eval.py screen --per-class "$PER_CLASS" --workers 12   # fixed eval set, no SFT faults
set -- $ORDER
while [ $# -gt 0 ]; do                 # two checkpoints at a time, 6 attempt workers each (12 in all, as in production)
  ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$1" --workers 6 &
  [ $# -gt 1 ] && ../env/bin/python ~/ckpt_eval/ws_eval.py all --llm "$2" --workers 6 &
  wait; shift; [ $# -gt 0 ] && shift
done
python3 ~/ckpt_eval/progress.py; python3 ~/ckpt_eval/score.py $ORDER
