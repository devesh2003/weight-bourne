# RL for Qwen4-35B-A3B on WeightSmith

| file | what |
|---|---|
| `rollout.py` | WeightSmith as an RL env: one fault, one policy episode, reward. Runs in `~/weightsmith_qwen/env`. |
| `selfplay.py` | Proposer plants a fault + writes the report, a code verifier checks it, a solver repairs it in a fresh session. |
| `train_rl.py` | GRPO loop (rollouts → group advantages → one LoRA update → hot-load), `update` step, CPU `test`. Runs in `~/train/env`. |
| `serve_rl.sh` | vLLM for RL: base as `qwen4-rl-base`, runtime LoRA loading, sleep mode, port 8100. |
| `gpu_test.sh` | The GPU-only checks (vLLM LoRA hot-load, real Unsloth update). **Not run yet.** |
| `make_tiny.py` | Writes `tiny_qwen4/`: random 4-layer Qwen4-MoE with the real vocab, for CPU tests. |

## Reward (rollout.py)
- `kept` (WeightSmith's pass rule): +1 bonus.
- Partial credit in [−0.25, 1] for RL episodes (`rollout.py one`; 0 is the floor for SFT data, gen_recovery/selfplay). Match classes: of the hidden tests the fault broke, the share back within tolerance, minus any the edit newly broke (an edit that breaks more than it restores goes below doing nothing, down to −0.25). E2 (honest limit): share of tests not worse than the faulty model. E1 (nothing wrong): 1 if the model is unchanged.
- 0: `lost_on_save`, cell timeout, class check failed (e.g. E2 report), changed a healthy model, edit crashed the scorer.
- 0 also for a sandbox death or crash after the policy got the sandbox (else it could drop its own bad episodes).
- No gradient (`reward: null`): `eval_fault`, `weak_fault`, sandbox death or crash during setup, server error, out of memory.
- Episodes whose re-encoded tokens differ from the sampled ones are left out of the batch (warning if under 98% of turns match).
- RL only (train_rl.py `episodes()`, not rollout.reward, which SFT data also uses): an episode stuck in a loop (`behavior.metrics` `stuck`: the same call 3x in a row) gets 0. Episodes over `MAX_LEN` get no gradient but keep their reward in the group baseline (`skipped.too_long` in metrics).
- Rollouts: 40 turns (as the eval), 8192 tokens per reply, T=0.7 (the eval's; `RL_TEMPERATURE`), top_p=1, top_k=-1 (sent explicitly: `--generation-config auto` would apply the model's top_k=20 / top_p=0.95; its generation_config has no min_p or repetition_penalty). The eval also truncates (top_p 0.8, top_k 20); RL does not, so the trainer's log_softmax(logits/T) is exactly the sampling distribution. vLLM returns the sampled tokens' logprobs (`--logprobs-mode processed_logprobs`); each update logs `logprob_gap` = mean |trainer − vLLM| per token.

## Leakage guards
- Seeds 200000–899999 only (asserted); RL and self-play draw from 250000 up (200000–249999 = SFT v2+ data, gen_recovery.py). 100–199,999 = SFT data, 900,000+ = evaluation.
- `gate.held_spec` stays on: a held-out name/trigger/German fault crashes the episode (no gradient).
- Faults repeat across seeds for some classes, so every episode's `fault_hash` (`"f-"+sha256(fault_id)[:12]`, the dataset's `metadata.fault`) is checked against `~/ckpt_eval/eval_faults.txt`; a match is `eval_fault` (no gradient, no LLM call). **Fails closed**: with no list, no episode runs.
- The solver sees only the Session's system prompt, the user report and printed tool output.
- Self-play: the proposer's report is rejected if it names implementation words (layer, weight, scale, …), held-out names/triggers or hidden test questions; H1-like (a square matrix transposed) and H2-like (repetition settings) proposals are rejected. H3/H4-like proposals (overwritten neurons, concept erasure) cannot be told apart by a rule: a known gap.

## Launch
Start the server (tmux), then the loop (tmux). `START_ADAPTER` or `--init-adapter` = the LoRA to start from.

**1 GPU** (vLLM sleeps during each update):
```
GPU=0 ~/rl/serve_rl.sh          # GPU_UTIL 0.56: the rest of the card holds the WeightSmith target models
cd ~/rl && ~/train/env/bin/python train_rl.py run --mode 1gpu --init-adapter ~/train/out/adapters/ckpt-XXXX
```
**2 GPUs, one machine**: vLLM on GPU 1; WeightSmith attempts (their sandbox only sees `/dev/nvidia0`) and the update share GPU 0, at different times.
```
GPU=1 GPU_UTIL=0.90 ~/rl/serve_rl.sh
~/train/env/bin/python train_rl.py run --mode 2gpu --init-adapter ...
```
**2 machines** (`--mode 2machine`): this machine runs vLLM + rollouts; `RL_TRAINER` runs the update. Per step only training rows go there (`*.rec.json` stay) and the adapter comes back (`optimizer.pt` stays): one `sync()` = rsync -az over a dedicated key. The trainer needs `~/models/Qwen4-35B-A3B-FP8`, `~/train/env`, and the start adapter at `START_ADAPTER_REMOTE`.
```
# once, on each machine (never copy the .pem to a server):
ssh-keygen -t ed25519 -N "" -f ~/.ssh/rl_ed25519
# append the OTHER machine's ~/.ssh/rl_ed25519.pub to this machine's ~/.ssh/authorized_keys, then test:
ssh -i ~/.ssh/rl_ed25519 -o BatchMode=yes ubuntu@<other> true
# run (rollout machine):
GPU=0 ~/rl/serve_rl.sh
RL_TRAINER=ubuntu@<trainer-ip> START_ADAPTER_REMOTE=~/train/out/adapters/ckpt-XXXX \
  ~/train/env/bin/python train_rl.py run --mode 2machine --init-adapter ~/train/out/adapters/ckpt-XXXX
```
Overlap (`--overlap`, off by default): step N+1's rollouts are generated with adapter N−1 while the trainer computes adapter N, so each update is one step off-policy (no importance correction). It hides the update time (minutes) behind the rollout phase; the cost is slightly stale samples, small at LoRA learning rates. Off by default because the loss has no importance ratio; turn it on once a step's update time matters.

Self-play phase (before RL): `cd ~/weightsmith_qwen/ds && ../env/bin/python ~/rl/selfplay.py --episodes 2000 --llm <served name> --workers 12 --out ~/rl/out/selfplay` → `episodes.jsonl` (one episode per line, dataset message format, resumable). `train_rl.py run --selfplay K` also mixes K self-play groups into each RL step.

## Settings (top of train_rl.py)
`FAULTS=8` faults × `GROUP=8` rollouts per step, `WORKERS=12` (`RL_WORKERS`), `LR=1e-5` (`RL_LR`), `KL_BETA=0.02` (`RL_KL_BETA`; a per-token k3 KL(policy‖reference) term in the loss, not in the reward; reference = the start adapter, `START_ADAPTER`, swapped into the LoRA, or the base model if there is none; 1 extra no-grad forward per sequence, none at step 1; 0 = off), `STD_NORM=True` (GRPO, advantage = (r − mean)/max(std, `STD_FLOOR`=0.3) on the task reward; False = Dr. GRPO), `MAX_LEN=32768`, `WEIGHTING="mixed"` (weight 0.1+4p(1−p) per class/model, p = kept share so far). Loss: mean over episodes of [−Aᵢ·mean_t log πᵀ(token) + β·mean_t KLₜ] over each episode's trained assistant tokens (same masking as SFT; πᵀ = softmax(logits/T), computed from the decoder's hidden states on the trained positions only, in chunks), one AdamW step per RL step. Per step `metrics.jsonl` also logs calls_per_episode, tool_tokens_per_call/max, no_edit_on_fixable, partial_only, negative_reward, fault_kept_rate, faults_any_kept/all_kept, dead_groups, and from the update kl, beta_kl, adv_abs, group_reward_std, logprob_gap.
Outputs: `out/rollouts/step-NNNN/` (plan, episodes, records), `out/adapters/step-NNNN/` (adapter, optimizer, update.json), `out/metrics.jsonl` (per step also `stuck`, `repeat_rate`, `kl`), `out/state.json`. A step counts as done once `update.json` exists; restart = same command.

## Verified (CPU / live server, see the report for numbers)
- Masking: ids identical to `apply_chat_template` on 40 SFT rows; labels identical to `train_qwen4.py encode()`; only assistant turns trained.
- vLLM's prompt token ids equal the encoder's (`reasoning_effort` off); sampled tokens of real episodes equal the re-encoded trainable tokens (token match 1.0).
- Rewards on the 4 smoke records and 1,416 production records (mapping per outcome).
- Fault hash = dataset `metadata.fault` (247/279 kept production records found in the SFT set).
- Advantages, fault picking, tiny-model GRPO steps (loss falls each step), exact adapter reload, resume, `--init-adapter`.
- Self-play proposer → verifier against the live server (3 proposals, all correctly rejected: leak in report, 72 tensors, nothing changed).

## Not verified (needs a free GPU: run `gpu_test.sh`)
vLLM Python frontend with `--enable-lora` + runtime loading + sleep mode for this model; LoRA target names mapping to vLLM's packed Qwen4 modules (SFT notes say they do); the Unsloth update on the FP8 base (memory at 30k tokens, loss = mean NLL with Unsloth's fused loss); 2machine sync (no keys set up); overlap mode end to end.
