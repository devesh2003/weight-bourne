#!/usr/bin/env bash
# Training env for Qwen4-35B-A3B LoRA: Unsloth release + the transformers/trl pins from Unsloth's Qwen4 FP8 notebook.
# unsloth 2026.12.14's metadata still caps transformers at 5.18, but Qwen4 needs 5.27 (the notebook force-installs it),
# so we override that one pin and let uv resolve everything else consistently.
set -euxo pipefail
export PATH=$HOME/.local/bin:$PATH UV_HTTP_TIMEOUT=300
cd ~/train
rm -rf env
uv venv env --python 3.12
. env/bin/activate
printf "transformers==5.27.0\ntrl==1.15.0\ndatasets==5.2.0\n" > overrides.txt  # datasets 5.2 (allowed by unsloth_zoo) is the one that works with huggingface-hub 2.x, which transformers 5.27 needs
uv pip install --override overrides.txt "unsloth==2026.12.14" "unsloth_zoo==2026.12.11" tiktoken xgrammar flash-linear-attention kernels  # xgrammar: imported by the Qwen4 tokenizer file
uv pip check || true
uv pip freeze > ~/train/requirements.lock
CUDA_VISIBLE_DEVICES="" python -c "import torch,transformers,peft,trl,huggingface_hub,datasets;print(torch.__version__,torch.version.cuda,transformers.__version__,peft.__version__,trl.__version__,huggingface_hub.__version__,datasets.__version__)"
echo INSTALL_OK
