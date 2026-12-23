#!/usr/bin/env bash
# NOT RUN YET. The GPU parts nothing else could test: run only when this GPU is free (no benchmark, no other vLLM).
# 1. starts serve_rl.sh on port 8101 (LoRA + sleep mode), 2. runs 2 real RL steps on Qwen4 in 1gpu mode with 2 faults x group 2:
#    prepare, rollouts on the base, vLLM sleep, Unsloth LoRA update on the FP8 base, wake, hot-load step-0001, rollouts with it,
#    update from step-0001 (adapter + optimizer reload), hot-load step-0002; 3. checks the adapters answer; 4. stops its server.
# Log: ~/rl/test/gpu/gpu_test.log. Outputs: ~/rl/test/gpu/out (metrics.jsonl, adapters/step-000N).
set -euo pipefail
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$free" -lt 76000 ] && { echo "only ${free} MiB free on GPU 0: needs the whole GPU"; exit 1; }
D=~/rl/test/gpu; rm -rf "$D/out"; mkdir -p "$D"; exec > >(tee -a "$D/gpu_test.log") 2>&1
export RL_VLLM_URL=http://127.0.0.1:8101 RL_OUT=$D/out RL_WORKERS=4
PORT=8101 GPU_UTIL=0.62 setsid ~/rl/serve_rl.sh > "$D/vllm.log" 2>&1 & VPID=$!
trap 'kill -- -$VPID 2>/dev/null || true' EXIT
for i in $(seq 120); do curl -sf $RL_VLLM_URL/v1/models >/dev/null && break; sleep 10; done
curl -sf $RL_VLLM_URL/v1/models | grep -q qwen4-rl-base || { echo "server did not start"; tail -30 "$D/vllm.log"; exit 1; }
echo "== sleep/wake round trip"; curl -sf -X POST "$RL_VLLM_URL/sleep?level=1" && curl -sf -X POST $RL_VLLM_URL/wake_up && echo ok
cd ~/rl && time ~/train/env/bin/python train_rl.py run --mode 1gpu --steps 2 --faults 2 --group 2
echo "== adapters served"; curl -s $RL_VLLM_URL/v1/models | python3 -c "import json,sys; print([m['id'] for m in json.load(sys.stdin)['data']])"
curl -sf $RL_VLLM_URL/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"step-0002","messages":[{"role":"user","content":"Say hello."}],"max_tokens":20,"reasoning_effort":"none"}' | head -c 400; echo
python3 -c "import json; [print({k: r[k] for k in ('step','reward','kept','loss','grad_norm','sequences','seq_tokens','token_match','rollout_phase_seconds','update_seconds','step_seconds')}) for r in map(json.loads, open('$D/out/metrics.jsonl'))]"
echo "gpu_test: done"
