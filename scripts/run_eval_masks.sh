#!/usr/bin/env bash
# Evaluate a set of masks on one split, ability by ability, in one model load per ability.
# Usage: run_eval_masks.sh TAG_PREFIX SPLIT "MASK_STEMS" "TASKS" "PER_CLASS"
#   e.g. run_eval_masks.sh sweep val "target_1 random_1_s0" "scene voice_emotion" "10 50"
# Masks are read from runs/masks/{A,B,C}/<stem>.npy (ABILITIES="B_attr ..." for others);
# results go to runs/<TAG_PREFIX>_<X>_<stem>/. WHERE=media|post zeroes them only there (adl.lesion).
# SKIP="<per task>" takes the items after the first SKIP per label (fresh items, T19).
# Rerun-safe: finished items are skipped.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
PREFIX=$1 SPLIT=$2 STEMS=$3 TASKS=$4 PER_CLASS=$5
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
R=$ADL_ROOT/runs
for X in ${ABILITIES:-A B C}; do
  masks=()
  for s in $STEMS; do masks+=("$R/masks/$X/$s.npy"); done
  # shellcheck disable=SC2086
  "$ADL_ROOT/venv/bin/python" -m adl.evaluate --split "$SPLIT" --tag "${PREFIX}_$X" \
    --where "${WHERE:-all}" --tasks $TASKS --per-class $PER_CLASS ${SKIP:+--skip-per-class $SKIP} --masks "${masks[@]}"
done
echo "EVAL_MASKS_OK $PREFIX $SPLIT"
