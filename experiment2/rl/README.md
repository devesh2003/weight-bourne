# RL and SFT for experiment 2
`loop.py` keeps one vLLM server and lets it sleep while `update.py` trains on the same GPU. `../sft/train.py` uses the same loader, loss code and optimizer.
Everything works on the token ids the server returned: no tokenizer, no chat template, no code from the model repository.

RUN.json: `model`, `view` (a folder of links it makes), `out`, `url`, `key_file`, `server_cmd` (list, or absent if a server is running), `parallel` (faults at once), `fault_minutes`
- commands: `episode_cmd` (training, top-p 1) and `eval_cmd`, with the fields `{cls} {key} {seed} {samples} {url} {adapter} {key_file} {out}`; no shell is involved
- train: `start_adapter`, `keys`, `seed_from`, `steps`, `faults`, `tries`, `lr`, `eval_at`, `eval_tries` {step: n}, `eval_faults` [[cls, key, seed]]
- eval: `evals` [{name, adapter, faults, tries}]
- SFT: `rows`, `lr`, `save_at`

Output: `step-NNNN/{rollouts, probe.json, adapter, metrics.json}`, `eval-NNNN/summary.json`, `FATAL` when a guard stopped it.
Stops: the server does not apply the adapter or one of its module groups; the logprob gap is over 0.3 at step 1, or 0.05 above its start for 3 steps; stuck episodes doubled; 75% dead groups for 5 steps.
Test (CPU): `python test_rl.py`
