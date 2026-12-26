#!/bin/bash
# Local archive explorer: the monitor's /evals and /episodes pages, reading the unpacked archives in ./home (no servers).
E=$(cd "$(dirname "$0")" && pwd)
cd "$E/app" && HOME="$E/home" WB_BIND=127.0.0.1 WB_PORT=${PORT:-8787} WB_TOKENIZER_JSON="$E/tokenizer/tokenizer.json" exec python3 monitor.py
# Layout it expects next to it (built 26 Dec from the server archives; not in git):
#   app/        monitor/ from this repo, with hosts.json = {"Archive #1 (Mac)": "local"}
#   home/       ckpt_eval/runs/<model>/*.json, sft2/gen, sft3/gen, weightsmith_qwen/ds/classes (unpacked from the packs)
#   tokenizer/  Qwen4's tokenizer.json (tokenizer-compat/ in the model folder), for exact token counts without vLLM
