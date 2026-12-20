#!/usr/bin/env bash
# T27d: every step of the size sweep that needs no GPU, in order, so the sweep starts the moment the card
# is free (docs/size-sweep.md). Safe beside another job on the card: CUDA is hidden from every step and
# the steps run at low CPU priority. Rerun-safe: each step skips or redoes its work deterministically.
# Usage: ADL_ROOT=... bash scripts/prep_cpu.sh   Ends with PREP_OK, or stops at the failing step.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" HF_HOME=$ADL_ROOT/hf OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
PY=$ADL_ROOT/venv/bin/python
step() { echo "== $(date '+%F %T') $*"; }

step "1/6 Python env and model weights (about 22 GB)"
nice -n 10 bash scripts/server_setup.sh
step "2/6 datasets: CREMA-D, Places365, Caltech101"
nice -n 10 bash scripts/fetch_data.sh
export HF_HUB_OFFLINE=1
step "3/6 manifests with the fixed splits"
nice -n 10 "$PY" -m adl.manifest > /dev/null
step "4/6 masks, 20% included, into \$ADL_ROOT/runs/masks"
mkdir -p "$ADL_ROOT/runs" && cp -R results/runs/masks "$ADL_ROOT/runs/"
step "5/6 every sweep item and mask against the committed runs (CPU encode, a few minutes)"
nice -n 10 "$PY" -m adl.sweep_check
step "6/6 driver and requirements.txt"
"$PY" -c "import torch; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda)"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader || true
nvidia-smi | grep -o "CUDA Version: [0-9.]*" || true
uv_bin=$(command -v uv || echo "$(python3 -m site --user-base)/bin/uv")
"$uv_bin" pip freeze --python "$PY" > "$ADL_ROOT/requirements.txt"
echo "PREP_OK. Driver CUDA must be >= the torch build above; if not, rerun with TORCH_CUDA=cu126."
echo "Start: WAIT_PID=<PID of the job now on the card> bash scripts/start_sweep.sh"
