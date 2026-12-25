# Wind-down queue (26 Dec)

Scripts that ran the last jobs on the three H100s without a Claude session, then archived what cannot be reproduced.

| Script | Where | What |
|---|---|---|
| `pack.sh <name>` | each server | pack non-reproducible data in `~` into `~/arch_<name>.tar.zst`, check it reads back, write `.sha` and `.done` |
| `getpack.sh <name> <host>` | Mac | wait for `.done`, pull with byte-offset resume, check sha256 |
| `qlib.sh` | each server | helpers: serve LoRAs with vLLM, fault eval (`ws_eval.py`), WeightBench run, collect results. Set `H2` to #2's address |
| `relay1.sh` | #1 | send v3+RL adapters, SFT v3 ckpt-0248 and a WeightBench copy to #2 |
| `chain1.sh` | #1 | after RL: WeightBench v3+RL step 32 (in a local copy `~/wb_q`), pack h1f |
| `chain2.sh` | #2 | after RL: fault eval v3+RL step 32, WeightBench SFT v3 ckpt-0248, pack h2f |
| `chain3.sh` | #3 | fault evals v3+RL 8/16/24, WeightBench plain RL step 32, final fault-eval table, pack h3f |

Progress: `~/queue.log` on each server. Details: [../../docs/kb/timeline.md](../../docs/kb/timeline.md).
