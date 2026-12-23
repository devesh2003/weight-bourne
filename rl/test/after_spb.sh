while pgrep -f "selfplay.py --episodes 3" >/dev/null; do sleep 10; done
cd ~/weightsmith_qwen/ds; rm -f ~/rl/test/ep/*
for j in "A3 qwen25-05b 200001 0" "A3 qwen25-05b 200001 1"; do set -- $j; ../env/bin/python ~/rl/test/rollout_smoke.py $1 $2 $3 $4 > ~/rl/test/ep_$1_$4.log 2>&1 & done; wait
for j in "E1 qwen3-06b 200003 0" "B2 smol-360m 200004 0"; do set -- $j; ../env/bin/python ~/rl/test/rollout_smoke.py $1 $2 $3 $4 > ~/rl/test/ep_$1_$4.log 2>&1 & done; wait
