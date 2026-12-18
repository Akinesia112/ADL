#!/usr/bin/env bash
# T4 pipeline check after Zhao et al.: ConAct emotion neurons for voice_emotion, top 0.5%, zeroed,
# each compared with a layer-matched random mask of the same size. Every step is rerun-safe.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
R=$ADL_ROOT/runs

# 1. Which loc items the intact model answers correctly (Zhao logs correct items only).
"$PY" -m adl.evaluate --tasks voice_emotion --split loc --per-class 300 --tag baseline
# 2. Firing counts on those items, same prompt and option order as the evaluation.
"$PY" -m adl.capture --task voice_emotion --split loc --per-class 300 --tag t4 \
  --correct-from "$R/baseline/voice_emotion.loc.jsonl"
# 3. One ConAct mask per emotion plus its layer-matched random twin.
[ -s "$R/t4/masks/masks.json" ] || "$PY" -m adl.select --acts "$R/t4/acts/voice_emotion.loc" \
  --label emotion --frac 0.005 --seeds 1 --out "$R/t4/masks"
# 4. Val accuracy per emotion under each mask.
"$PY" -m adl.evaluate --tasks voice_emotion --split val --per-class 100 --tag t4 --masks "$R"/t4/masks/*.npy
echo T4_OK
