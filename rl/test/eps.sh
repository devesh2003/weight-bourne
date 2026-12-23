cd ~/weightsmith_qwen/ds; mkdir -p ~/rl/test/ep; rm -f ~/rl/test/ep/*
run() { ../env/bin/python ~/rl/test/rollout_smoke.py $1 $2 $3 $4 > ~/rl/test/ep_$1_$4.log 2>&1; }
run A3 qwen25-05b 200001 0 & run E1 qwen3-06b 200003 0 & wait
run E2 qwen25-05b 200005 0 & run A3 qwen25-05b 200001 1 & wait
