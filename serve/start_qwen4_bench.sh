#!/usr/bin/env bash
# Run WeightBench for qwen4-35b-a3b against the local vLLM server (127.0.0.1:8000), in tmux session "wb".
#   start_qwen4_bench.sh            all 42 tasks
#   start_qwen4_bench.sh GLOB,GLOB  only those tasks (smoke test)
# Finished runs are skipped, so running it again continues where it stopped. Watch: tail -f ~/weightbench/run-logs/run.log
set -euo pipefail
ONLY=${1:-*}
cd ~/weightbench
curl -sf http://127.0.0.1:8000/v1/models >/dev/null || { echo "vLLM server is not up on :8000"; exit 1; }
if tmux has-session -t wb 2>/dev/null; then echo "tmux session wb exists: tmux attach -t wb"; exit 1; fi
export SARVAM_API_KEY=local SKIP_KEY_CHECK=1      # the agent requires a key variable; vLLM ignores it
export WB_LIMIT_MODELS=${WB_LIMIT_MODELS:-32} WB_LIMIT_LM=${WB_LIMIT_LM:-6} WB_LIMIT_GPU=${WB_LIMIT_GPU:-2} WB_LIMIT_FLOORS=${WB_LIMIT_FLOORS:-2}
AGENT_ARGS="--base-url http://127.0.0.1:8000/v1 --max-context 220000"
tmux new-session -d -s wb -e SARVAM_API_KEY=local -e SKIP_KEY_CHECK=1 -e "WB_LIMIT_MODELS=$WB_LIMIT_MODELS" -e "WB_LIMIT_LM=$WB_LIMIT_LM" \
  -e "WB_LIMIT_GPU=$WB_LIMIT_GPU" -e "WB_LIMIT_FLOORS=$WB_LIMIT_FLOORS" \
  "bash sarvam-agent/run_server.sh --models qwen4-35b-a3b --effort high --rpm 100000 --allow-port 8000 --only '$ONLY' --agent-args '$AGENT_ARGS'; echo; echo 'run_server ended'; sleep infinity"
echo "started (only=$ONLY, models=$WB_LIMIT_MODELS lm=$WB_LIMIT_LM gpu=$WB_LIMIT_GPU). Watch: tail -f ~/weightbench/run-logs/run.log"
