#!/bin/bash
# #2: 3 extra workers for the slowest run, minicpm5-2b-think. join2.sh stops the model servers at its end, so stop these workers then:
# a fault they had not finished has no record, and #3 runs it.
cd ~/weightsmith_qwen/ds
WS_EVAL_URL=http://127.0.0.1:8000/v1/chat/completions WS_EVAL_EXTRA='{"chat_template_kwargs": {"enable_thinking": true}}' \
  ../env/bin/python ~/smalleval/ws_eval_mid.py all --llm minicpm5-2b --name minicpm5-2b-think --effort high --workers 3 >> ~/smalleval/eval_mid.log 2>&1 &
P=$!; while kill -0 $P 2>/dev/null; do grep -q SMALLEVAL2_DONE ~/queue.log && { pkill -f ws_eval_mid[.]py; break; }; sleep 1; done; echo "help over"
