#!/bin/bash
# #3, 26 Dec: WeightSmith 100-fault eval (same settings as the Qwen4 runs: T=0.7, top_p=0.8, 16k tokens/turn, 40 turns, 2 passes)
# on two small models, thinking off and on. Starts at chain3's QUEUE3_DONE. Log ~/queue.log
export H2=unused; source ~/qlib.sh; set -uo pipefail
until grep -q "QUEUE3_DONE" ~/queue.log || ! tmux has-session -t =queue 2>/dev/null; do sleep 3; done   # the h3f pack is CPU only and may still run
log "smalleval: chain3 finished, starting"; tmux kill-session -t =qwen4 2>/dev/null; gpu_free; clean_res
MC=$(ls -d ~/.cache/huggingface/hub/models--openbmb--MiniCPM5-2B/snapshots/*); LF=$(ls -d ~/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/*)
sv(){ local name=$1 path=$2 port=$3 len=$4 tp=$5 util=$6;   # small shares: the faults' sandboxes (3.5-9.5 GB each) are the bottleneck
  tmux new-session -d -s "sv-$name" "~/vllm_env/bin/vllm serve $path --served-model-name $name \
  --host 127.0.0.1 --port $port --trust-remote-code --enable-prefix-caching --enable-chunked-prefill --max-model-len $len \
  --max-num-seqs 64 --max-num-batched-tokens 16384 --gpu-memory-utilization $util --enable-auto-tool-choice --tool-call-parser $tp \
  --reasoning-parser qwen3 --generation-config auto --disable-log-requests 2>&1 | tee -a ~/smalleval/serve_$name.log"; }
sv minicpm5-2b "$MC" 8000 131072 minicpm5 0.18
for i in $(seq 300); do curl -sf 127.0.0.1:8000/v1/models >/dev/null && break; sleep 3; done
sv lfm3-1.7b "$LF" 8001 131072 qwen3_coder 0.13
for i in $(seq 300); do curl -sf 127.0.0.1:8001/v1/models >/dev/null && break; sleep 3; done
curl -sf 127.0.0.1:8000/v1/models >/dev/null && curl -sf 127.0.0.1:8001/v1/models >/dev/null || { log "smalleval: a vLLM server did not start (see ~/smalleval/serve_*.log)"; exit 1; }
log "smalleval: vLLM up: minicpm5-2b :8000, lfm3-1.7b :8001"
smoke(){ local m=$1 port=$2 think=$3; curl -s 127.0.0.1:$port/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"$m\",\"max_tokens\":4000,\"temperature\":0.7,\"top_p\":0.8,\"chat_template_kwargs\":{\"enable_thinking\":$think},\"messages\":[{\"role\":\"user\",\"content\":\"Use the python tool to compute 17*23, then tell me the result.\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"python\",\"description\":\"Run Python code\",\"parameters\":{\"type\":\"object\",\"properties\":{\"code\":{\"type\":\"string\"}},\"required\":[\"code\"]}}}]}" \
  | python3 -c "import json,sys;o=json.load(sys.stdin);m=o['choices'][0]['message'];print('$m think=$think','finish',o['choices'][0]['finish_reason'],'| reasoning',len(m.get('reasoning') or ''),'chars | content',repr((m.get('content') or '')[:150]),'| tool_calls',json.dumps(m.get('tool_calls'))[:200])"; }
for t in false true; do smoke minicpm5-2b 8000 $t; smoke lfm3-1.7b 8001 $t; done > ~/smalleval/smoke.txt 2>&1
log "smalleval: smoke test written to ~/smalleval/smoke.txt; waiting for ~/smalleval/go"
until [ -e ~/smalleval/go ]; do sleep 2; done
ev(){ local m=$1 port=$2 think=$3 eff=$4 name=$1-$5
  log "smalleval: fault eval $name"
  (cd ~/weightsmith_qwen/ds && for p in 1 2; do WS_EVAL_URL=http://127.0.0.1:$port/v1/chat/completions \
     WS_EVAL_EXTRA="{\"chat_template_kwargs\": {\"enable_thinking\": $think}}" \
     ../env/bin/python ~/smalleval/ws_eval.py all --llm $m --name $name --effort $eff --workers 5 >> ~/smalleval/eval_$name.log 2>&1; done)
  log "smalleval: $name EVAL_DONE: $(ls ~/ckpt_eval/runs/$name | wc -l) records"; }
ev minicpm5-2b 8000 false none nothink & ev minicpm5-2b 8000 true high think &
ev lfm3-1.7b 8001 false none nothink & ev lfm3-1.7b 8001 true high think & wait
M="qwen4-35b-a3b minicpm5-2b-nothink minicpm5-2b-think lfm3-1.7b-nothink lfm3-1.7b-think"
python3 ~/ckpt_eval/score.py $M > ~/smalleval/score.txt 2>&1
log "SMALLEVAL_DONE (~/smalleval/score.txt)"
