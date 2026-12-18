#!/usr/bin/env bash
# T8: test split. Usage: run_test.sh face|rest [X:size ...]
#   face = video tasks (needs ~19.4 GB); rest = image and audio tasks (fits 18.5 GB).
#   No X:size arguments: the intact model. With e.g. A:1 B:0.5 C:2: each ability's target mask
#   and its 3 layer-matched random masks at that size. Rerun-safe.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
R=$ADL_ROOT/runs
# Emotion tasks keep 100 items per class (own and B<->C cells). The others were cut after the first
# mask showed 17-25 min per mask; smaller per-class samples are prefixes of the larger ones, so
# finished items are reused and the baseline is matched item by item.
case $1 in
  face) TASKS="face_emotion face_sex face_age"; PC="100 75 50" ;;
  rest) TASKS="scene object voice_emotion voice_sex voice_sentence voice_age"; PC="15 10 100 75 10 50" ;;
  *) echo "first argument must be face or rest" >&2; exit 2 ;;
esac
shift
if [ $# -eq 0 ]; then
  # shellcheck disable=SC2086
  "$PY" -m adl.evaluate --split test --tag baseline --tasks $TASKS --per-class $PC
fi
for spec in "$@"; do
  X=${spec%%:*} r=${spec##*:}
  # shellcheck disable=SC2086
  "$PY" -m adl.evaluate --split test --tag "test_$X" --tasks $TASKS --per-class $PC \
    --masks "$R/masks/$X/target_$r.npy" "$R/masks/$X/random_${r}_s0.npy" \
            "$R/masks/$X/random_${r}_s1.npy" "$R/masks/$X/random_${r}_s2.npy"
done
echo "TEST_OK $*"
