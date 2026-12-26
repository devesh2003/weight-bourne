#!/bin/bash
# usage: pack.sh <name> — pack non-reproducible data in ~ into ~/arch_<name>.tar.zst, check it, write .sha and .done
N=$1; cd ~ && rm -f ~/arch_$N.done
nice -n 19 tar cf - --exclude=./models --exclude=./vllm_env --exclude=./weightbench --exclude=./rtx_backup --exclude=./wheels --exclude=./ccbuild --exclude=./weightsmith_qwen/env --exclude=./weightsmith_qwen/ds/tmp --exclude=./weightsmith_qwen/ds/core --exclude=./weightsmith_qwen/ds/classes --exclude=./.* --exclude=env --exclude=unsloth_compiled_cache --exclude=__pycache__ --exclude=*.pyc --exclude=.sarvam_key --exclude=./arch_* --exclude=./wb_q --exclude=./wb_results/*/submission --warning=no-file-changed --ignore-failed-read . | nice -n 19 zstd -3 -T4 -q -f -o ~/arch_$N.tar.zst.part || exit 1
zstd -dc ~/arch_$N.tar.zst.part | tar tf - > /dev/null || { echo "$(date -u +%FT%TZ) $N pack unreadable" >> ~/arch_log; exit 1; }
mv ~/arch_$N.tar.zst.part ~/arch_$N.tar.zst && sha256sum ~/arch_$N.tar.zst > ~/arch_$N.sha && echo PACKDONE > ~/arch_$N.done
echo "$(date -u +%FT%TZ) $N packed $(stat -c %s ~/arch_$N.tar.zst) bytes" >> ~/arch_log
