#!/usr/bin/env bash
# T3: intact-model task performance on one split (default val). Rerun-safe.
set -euo pipefail
SPLIT=${1:-val}
cd /tmp2/rayhuang/adl/repo
export HF_HOME=/tmp2/rayhuang/adl/hf HF_HUB_OFFLINE=1
/tmp2/rayhuang/adl/venv/bin/python -m adl.evaluate --split "$SPLIT" --tag baseline \
  --tasks voice_emotion face_emotion voice_emotion_hba voice_sex face_sex voice_sentence face_age voice_age scene object \
  --per-class 100 100 100 300 300 50 200 200 0 0
echo BASELINES_OK
