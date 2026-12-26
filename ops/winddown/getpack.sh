#!/bin/bash
# usage: getpack.sh <name> <ip> — wait for the server-side archive, pull it resumably, check its sha256
K=~/.ssh/pw-lambda.pem; A=~/Desktop/Pinewheel/weight-bourne-archive/packs; N=$1; H=$2; mkdir -p $A
S="ssh -i $K -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=8"
until $S ubuntu@$H "test -f ~/arch_$N.done" 2>/dev/null; do sleep 60; done
for i in $(seq 1 200); do
  have=$(stat -f %z $A/arch_$N.tar.zst 2>/dev/null || echo 0); total=$($S ubuntu@$H "stat -c %s ~/arch_$N.tar.zst")
  [ "$have" = "$total" ] && break
  $S ubuntu@$H "tail -c +$((have+1)) ~/arch_$N.tar.zst" >> $A/arch_$N.tar.zst
  echo "$(date -u +%H:%M) $N rsync retry $i"; sleep 30
done
want=$($S ubuntu@$H "cut -d' ' -f1 ~/arch_$N.sha"); got=$(shasum -a 256 $A/arch_$N.tar.zst | cut -d' ' -f1)
[ "$want" = "$got" ] && echo "$(date -u +%H:%M) $N VERIFIED $(du -h $A/arch_$N.tar.zst | cut -f1)" || echo "$(date -u +%H:%M) $N SHA MISMATCH"
