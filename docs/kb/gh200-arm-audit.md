# GH200 (aarch64) audit: moving the RL workload off H100 #3

25 Dec 2026, about 10:30-11:05 a.m. IST. Source: H100 #3 (x86_64, H100 **PCIe** 80 GB, driver 580.105.08, Ubuntu 24.04,
Python 3.12.3, uv 0.14.0), inspected read-only while the RL pilot was running. Target: a Lambda GH200
(aarch64 Grace, 64 vCPU, 525 GB RAM, "NVIDIA GH200 480GB" with 97,871 MiB HBM3, sm90, driver 580.105.08, Ubuntu 24.04.5,
glibc 2.39, Python 3.12.3, system nvcc 12.8 at /usr/bin/nvcc, as on #3; nvidia-smi: Addressing Mode ATS, C2C Enabled).

## Verdict

**Nothing is blocked.** All three envs install on aarch64 with **exactly #3's versions**. Every native package has an
aarch64 wheel: PyPI, the vLLM per-commit index, the PyTorch cu132 index and the FlashInfer cu130 index.
Built and smoke-tested on the GH200 (details below).

| Component | Verdict | Evidence |
|---|---|---|
| vLLM server (`~/vllm_env`, nightly 0.36.0rc1.dev694+g63e71198a, torch 2.14.0+cu132, flashinfer 0.7.7) | works (kernel level); full serve not yet run | wheels.vllm.ai/63e71198…/vllm/ has `cp311-abi3-manylinux_2_28_aarch64`; same 11 compiled `.so` files as the x86 wheel; FP8 block MoE, CUTLASS FP8, FA3, Triton, sleep mode and FlashInfer pass on GPU |
| Trainer (`~/train/env`, unsloth 2026.12.14, unsloth_zoo 2026.12.11, torch 2.14.1, triton 3.8.0, transformers 5.27.0) | works | freeze identical to #3; Unsloth LoRA fwd/bwd on tiny Qwen4 on GPU and fla gated-delta-rule Triton fwd/bwd pass |
| WeightSmith (`~/weightsmith_qwen/env`, torch 2.16.0+cu132, triton 3.9.0, transformers 5.27.1) | works | freeze identical; `python -m core.selftest smol-360m` gives 14/14 PASS, including the bwrap sandbox on the GPU, no network, read-only model, exact replay |
| ds/core sandbox (`sudo -n bwrap`, setpriv, /dev/nvidia* binds, /dev/shm) | works, no change needed | no x86 code, docker or seccomp. `/lib64` does not exist on aarch64, so its symlink dangles, which is harmless. Root bwrap works without the AppArmor profile (`kernel.apparmor_restrict_unprivileged_userns=1`; unprivileged bwrap fails, as expected) |
| core.gpu (`/dev/shm/ds_gpu_reservations`, nvidia-smi queries) | works | exercised by selftest (`gpu.reserve`) |
| Other files (rl/*.py, ckpt_eval/*, compare4.py, serve scripts, tiny_qwen4, encoding_qwen4.py + tiktoken) | works (inferred) | imports are only stdlib, torch, transformers, peft, unsloth, safetensors and pyarrow (all with aarch64 wheels); tiktoken 0.14.0 and xgrammar 0.2.9 have aarch64 wheels; no arch-specific code found |

## What was installed on the GH200

Script: `~/gh200_setup/gh200_build.sh vllm|train|ws`. It uses #3's live package lists, dumped with importlib.metadata
into `~/gh200_setup/freeze_*.txt`, and writes `new_*.txt` plus a diff for each env. Build times were measured on the
first run:

- `~/vllm_env`, 45 s: `uv venv --python /usr/bin/python3.12`, then
  `uv pip install --prerelease=allow --index-strategy unsafe-best-match --extra-index-url https://wheels.vllm.ai/63e71198aabc0bede331cbc32fc7bbba9283d881 --extra-index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://flashinfer.ai/whl/cu130 --extra-index-url https://flashinfer.ai/whl -r freeze_vllm_env.txt`.
  The result is identical to #3 plus 2 extra packages pulled in on aarch64: `flashinfer-jit-cache-sm110a` and
  `-sm121a` (0.7.7+cu130). These are prebuilt kernels for other GPU archs, never loaded on sm90.
- `~/train/env`, about 75 s: `uv pip install --override overrides(transformers==5.27.0, trl==1.15.0, datasets==5.2.0) -r freeze_train_env.txt`.
  **First attempt failed**: the exact lock alone is unsatisfiable, because unsloth 2026.12.14 caps transformers at
  ≤5.18. Fixed with the same override that `~/train/install.sh` uses. The result is identical to #3.
  torch shows as `2.14.1+cu130`, the same CUDA 13.0 build #3 runs (#3's update log prints "torch 2.14.1+cu130").
  `uv pip check` warns that `nvidia-cusparselt-cu13` was "built for a different platform": its wheel is tagged
  `manylinux2014_sbsa`, but the .so is ARM aarch64 ELF. Harmless.
- `~/weightsmith_qwen/env`, 8 s: `uv venv --python /usr/bin/python3.12 --seed`, then the cu132 index with `-r` the WS
  pins. Identical to #3. It must use `/usr/bin/python3.12`: the sandbox binds `/usr` and runs `/env/bin/python`, which
  links to it.
- The 5 WeightSmith target models at #3's pinned revisions went into `~/.cache/huggingface`, with refs/main written so
  that `HF_HUB_OFFLINE=1` works (about 1 min, 9.2 GB). The 35B model was not downloaded; the user is copying it.
- Nothing was written into the copied folders, apart from creating `~/train/env` and `~/weightsmith_qwen/env`. Smoke
  tests ran from `~/gh200_setup/smoke` with `PYTHONDONTWRITEBYTECODE=1`. No system or AppArmor changes were made, and
  no apt installs were needed (bubblewrap, build-essential and python3.12-dev were already present).

## Smoke test results (GH200 GPU, all PASS)

vLLM env (`~/gh200_setup/smoke_vllm.py`, `smoke_moe2.py`):
- The compiled extensions import: `_C_stable_libtorch`, `_moe_C_stable_libtorch`, `cumem_allocator`, FA2/FA3, plus flashinfer 0.7.7.
- FP8 block-quant [128,128] fused MoE (Triton, `fused_experts` with `fp8_w8a8_moe_quant_config`): relative error 0.044
  vs fp32 dequantized weights, and **0.018 vs an emulation that also quantizes the activations**.
- CUTLASS FP8 scaled_mm on sm90: relative error 0.0017. `cutlass_scaled_mm_supports_block_fp8(90)` is True.
- vLLM FlashAttention-3 varlen, causal, bf16: max absolute error 0.0039 vs SDPA.
- Triton JIT works, and the LoRA (punica) Triton ops import. The serve log on #3 shows `_lora_shrink_kernel` and
  `_lora_expand_kernel` are Triton too.
- Sleep mode: CuMemAllocator sleep (weights offloaded) then wake_up. The weights come back bit-exact, and memory is freed while asleep.
- A prebuilt FlashInfer kernel (rmsnorm) runs on aarch64.

Trainer env (`smoke_train.py`):
- Unsloth `FastLanguageModel` on `~/rl/tiny_qwen4`: bf16, the 7 train_rl TARGETS, r16, `use_gradient_checkpointing="unsloth"`.
  Forward and backward on 1024 tokens: 26/26 LoRA tensors get finite grads. The Unsloth banner says "Fast Qwen4_MoE patching", Max memory 94.5 GB.
- fla `chunk_gated_delta_rule` fwd/bwd passes.
- bitsandbytes 0.51.0, xformers 0.0.36, torchao 0.18.0, cut_cross_entropy and kernels import.
- Pinned host↔GPU copy over NVLink-C2C: **H2D 354 GB/s, D2H 278 GB/s** (4 GiB × 5).

WeightSmith env: `core.selftest smol-360m` gives 14/14 PASS; sandbox start 5.7 s, all checks 36 s.

## Numerics and version drift

- **No version drift is forced**: all three envs have #3's exact pins. The only additions are the 2 unused FlashInfer
  arch packages.
- **Bit-identical numerics vs #3 are still not expected** (inference). #3 is an H100 *PCIe* (114 SMs); the GH200's
  H100 has 132 SMs and HBM3. SM-count-dependent splits and different kernel choices (cuBLAS heuristics, FlashAttention
  num_splits, Triton autotune picks) can change accumulation order. Expect tiny logprob differences, of the same kind
  as #3 vs #2 already. train_rl's MISMATCH_NATS and token_match guards cover this. On the first GH200 step, watch
  `token_match` and the per-row logprob gap.
- Same behaviour as #3, so keep it that way:
  - vLLM uses the **default** fused-MoE config. There is no tuned file for H100_PCIe or for GH200_480GB (checked in
    the wheel's `fused_moe/configs`).
  - **DeepGEMM is disabled** on both machines, because vLLM finds system nvcc 12.8. Do not set CUDA_HOME to the pip
    nvcc 13.2: that would switch on DeepGEMM and change the FP8 GEMM path.
  - Unsloth logs "xformers does not load with torch 2.14.1+cu130" and runs with Hub kernels off
    (`use_kernels = False`, offline) on both machines.
- **Expected difference: Unsloth `offload_layers="auto"` placement.** On #3 it keeps the embedding (0.95 GiB) and 5
  of 40 decoder layers (4.13 GiB) in host RAM. With 94.5 GB it will probably keep everything on the GPU (inference;
  untested until the model is copied). This changes speed and memory, not the maths: offloaded layers are streamed in
  for compute. It may also help with #3's Xid 43 trainer crashes: the parallel Xid audit (timeline, 11:05 a.m.) names the layer offload
  as the top suspect. That is an inference, not tested.

## Memory (inference unless marked measured)

- Total HBM is 97,871 MiB (measured), against 81,559 MiB on #3.
  - **To match #3's vLLM footprint, set GPU_UTIL=0.47**: 0.56 × 81,559 = 45,673 MiB = 0.467 of 97,871. This keeps the
    same KV capacity and batching.
  - Keeping 0.56 gives vLLM 54,808 MiB, about 9 GB more KV.
- **Coexistence of vLLM and the trainer: no, keep sleep/wake.** vLLM ~44.6 GiB + trainer peak 51-60 GiB = 96-105 GiB
  against 95.6 GiB total, before CUDA contexts. Shrinking vLLM to weights plus minimal KV (~40 GB) would still leave
  no safe margin. Unsloth's "auto" would then just offload more layers.
- Sleep/wake gets cheaper. At the measured 278/354 GB/s, offloading ~37 GB of weights takes ~0.1-0.15 s each way,
  against roughly 0.7-1 s over PCIe Gen5. That is small next to the ~460-510 s updates on #3 (steps 15-18).
- **Unsloth CPU offload over C2C**: about 5-6× the host bandwidth of #3's PCIe Gen5 x16 (64 GB/s nominal per
  direction; not measured on #3, because GPU use there is off-limits). That helps "smartly offload gradients" and
  any offloaded layers. The bigger gain is likely that nothing needs offloading.
- During rollouts with vLLM at 0.47, about 50 GiB is left for WeightSmith attempts (3.5-9.5 GB each via core.gpu),
  against ~34 GiB on #3. More local concurrency is possible if RL_REMOTE is dropped.

## Ranked risks / what is still untested

1. **Full serve of the real Qwen4-35B-A3B-FP8** (waiting for the model copy). It would exercise, at full size: the FP8
   MoE, the `--kv-cache-dtype nvfp4` KV cache on sm90, and FlashInfer's **JIT-compiled GDN prefill** (built with
   system nvcc 12.8 on aarch64 at first start). It would also cover runtime LoRA loading and `/sleep`/`/wake_up`.
   - If the GDN JIT fails, the fallback is `--gdn-prefill-backend triton`, but that differs from #3's numerics.
   - Test with `~/rl/gpu_test.sh`. It needs the whole GPU: it checks for ≥76,000 MiB free, starts serve_rl at
     GPU_UTIL 0.62 and runs 2 RL steps. Or do a serve-only start, one request and a sleep/wake round trip.
2. **Unsloth's load of the real FP8 35B** (`offload_layers="auto"`, trust_remote_code), with the first
   torch.compile/inductor build on aarch64. Only tested on the tiny model.
3. Items not on the GH200 that a run needs:
   - `~/dataset_final` (used by `train_rl.py test`);
   - the SSH key for RL_REMOTE to #2 (`~/.ssh/rl2_ed25519`; the user's call);
   - any START_ADAPTER (e.g. `~/sft3/...`) and the pilot's out dir if resuming;
   - the FlashInfer autotune cache (rebuilt automatically).
4. Unsloth's `unsloth_compiled_cache` is generated Python, so it is arch-independent; it is regenerated in the cwd on
   first import. The torch inductor and Triton caches (`/tmp/torchinductor_ubuntu`, `~/.triton`) rebuild on first use.
   Expect a slower first update.
5. `kernels--kernels-community--quantization-bitsandbytes` is in #3's HF cache but not on the GH200. It is probably
   unused with `load_in_4bit=False` (inferred).

## Setup time

- **Measured:** about 2.5 min to build all three envs, ~1 min for the small models, ~5 min of smoke tests.
- **Fresh GH200 from scratch:** about 15-20 min, plus the model copy.
- **Real-model validation (inference):** about 10 min for a serve-only check, 30-60 min for `gpu_test.sh`'s 2 steps.
