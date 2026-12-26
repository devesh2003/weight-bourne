#!/bin/bash
# #3: every 20 s, copy new small-model records #2 <-> #3 (newer wins) and keep a copy of every crashed record, as a retry overwrites it.
P=ubuntu@${1:?address of \#2}; E="ssh -i $HOME/.ssh/rl2_ed25519 -o BatchMode=yes -o ConnectTimeout=15"; R=ckpt_eval/runs; cd ~
while ! grep -q SMALLEVAL_DONE ~/queue.log; do
  for r in minicpm5-2b-nothink minicpm5-2b-think lfm3-1.7b-nothink lfm3-1.7b-think; do
    mkdir -p $R/$r smalleval/crashed/$r
    rsync -au --include='*.json' --exclude='*' -e "$E" $R/$r/ $P:$R/$r/ && rsync -au --include='*.json' --exclude='*' -e "$E" $P:$R/$r/ $R/$r/
    for f in $(grep -lE '"outcome": "(crashed|sandbox_died)"' $R/$r/*.json 2>/dev/null); do cp -pn $f smalleval/crashed/$r/$(basename $f .json).$(stat -c %Y $f).json; done
  done; sleep 20
done; $E $P 'touch ~/smalleval/h3_done'; echo "$(date -u +%FT%TZ) sync over"
