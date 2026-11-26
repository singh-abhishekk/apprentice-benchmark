#!/bin/bash
# Runs on the rented machine. No tokens, no keys.
set -o pipefail
cd ~/intent
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
date -u '+%F %T UTC setup start'
rm -rf .venv && uv venv --managed-python --python 3.12 .venv && test -f "$(.venv/bin/python -c "import sysconfig;print(sysconfig.get_paths()[\"include\"])")/Python.h" && uv pip install --python .venv/bin/python -r intent_requirements.txt || { echo SETUP-FAILED; exit 1; }
nvidia-smi
.venv/bin/python -c 'import torch; assert torch.version.cuda == "12.9"; assert torch.cuda.get_device_capability() == (12, 0); assert torch.cuda.is_bf16_supported(including_emulation=False); x = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16); assert (x @ x)[0, 0].item() == 256; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())' || { echo CHECK-FAILED; exit 1; }
date -u '+%F %T UTC full start'
.venv/bin/python -u intent_cuda.py all --data prepared --out full 2>&1 | tee -a full.log
echo "FULL-EXIT $?"
date -u '+%F %T UTC full end'
