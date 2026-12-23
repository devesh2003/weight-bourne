"""TEST ONLY: real rollouts against the live server before ~/ckpt_eval/eval_faults.txt exists. The eval-fault check is stubbed here,
so these episodes go to ~/rl/test/ep only and are never trained on (their fault hashes are checked against the list once it exists)."""
import json, sys
sys.path.insert(0, "/home/ubuntu/rl")
import rollout as R
R.eval_faults = lambda: set()
cls, key, seed, sample = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
r = R.episode("qwen4-35b-a3b", cls, key, seed, sample)
f = f"/home/ubuntu/rl/test/ep/{cls}_{key}_{seed}_{sample}.json"
R.save(R.training_row(r), f); R.save(r, f.replace(".json", ".rec.json"))
print(json.dumps({k: r.get(k) for k in ("outcome", "reward", "fault_hash", "turns", "gen_tokens", "ctx_tokens", "llm_seconds", "seconds", "total_seconds")}))
