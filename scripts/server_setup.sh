#!/usr/bin/env bash
# Build the Python env and download Qwen2.5-Omni-7B under $ADL_ROOT.
# Idempotent: rerun after any failure and it only does the missing work.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"

ROOT=$ADL_ROOT
mkdir -p "$ROOT"/hf "$ROOT"/uv-cache "$ROOT"/data "$ROOT"/runs
export UV_CACHE_DIR="$ROOT/uv-cache" HF_HOME="$ROOT/hf"

UV=$(command -v uv || echo "$HOME/.local/bin/uv")
[ -x "$UV" ] || pip3 install --user --quiet uv

PY="$ROOT/venv/bin/python"
[ -x "$PY" ] || "$UV" venv --python /usr/bin/python3.10 "$ROOT/venv"

# cu128 wheels run on every card we use (A6000, 6000 Ada, PRO 5000 Blackwell sm_120).
"$UV" pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
"$UV" pip install --python "$PY" \
  transformers==4.52.4 accelerate qwen-omni-utils librosa soundfile av \
  numpy scipy pandas pillow "huggingface_hub<1.0"

"$PY" - <<'EOF'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen2.5-Omni-7B"))
EOF

"$PY" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
echo SETUP_OK
