#!/usr/bin/env bash
# T3: intact-model task performance on one split (default val). Rerun-safe.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
SPLIT=${1:-val}
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
"$ADL_ROOT/venv/bin/python" -m adl.evaluate --split "$SPLIT" --tag baseline \
  --tasks voice_emotion face_emotion voice_emotion_hba voice_sex face_sex voice_sentence face_age voice_age scene object \
  --per-class 100 100 100 300 300 50 200 200 0 0
echo BASELINES_OK
