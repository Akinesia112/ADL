#!/usr/bin/env bash
# T30 / T31 (docs/test-plan.md): conflict clips, and the audio before the video.
# Usage: run_t30.sh STEP...
#   manifest  build data/manifests/cremad_conflict*.jsonl from this host's CREMA-D manifest (CPU; run it first)
#   check     adl.t30_check: the prompts hold the two inputs in the planned order (GPU)
#   t30       conflict clips, video first: five options without neutral, then six options; and, for the
#             intact model only, the face clip alone and the voice clip alone
#   t31       audio first: the congruent task, the conflict clips, and the congruent task video first again
# Each of t30 and t31 runs the intact model, then B_media_excl 1% and C_media_excl2 1% with their three
# random masks, zeroed at the media tokens. Run all steps in one gpu_run.sh call so they share one card:
#   scripts/gpu_run.sh 24576 bash scripts/run_t30.sh check t30 t31
# Every step is rerun-safe: finished items are skipped.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
S="target_1 random_1_s0 random_1_s1 random_1_s2"

run() {  # run PREFIX "TASKS" "PER_CLASS"
  # shellcheck disable=SC2086
  "$PY" -m adl.evaluate --split test --tag "$1_baseline" --tasks $2 --per-class $3
  for X in B_media_excl C_media_excl2; do
    WHERE=media ABILITIES=$X bash scripts/run_eval_masks.sh "$1_media" test "$S" "$2" "$3"
  done
}

for step in "$@"; do
  case $step in
    manifest) "$PY" -m adl.conflict ;;
    check) "$PY" -m adl.t30_check ;;
    t30)
      run t30_test "conflict_emotion5 conflict_emotion" "0 0"
      "$PY" -m adl.evaluate --split test --tag t30_test_baseline --tasks conflict_face_only conflict_voice_only \
        --per-class 0 ;;
    t31) run t31_test "av_emotion_af conflict_emotion_af av_emotion" "100 0 100" ;;
    *) echo "unknown step: $step" >&2; exit 2 ;;
  esac
  echo "T30_STEP_OK $step"
done
