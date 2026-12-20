#!/usr/bin/env bash
# T28 (docs/test-plan.md): B with its exclusion checked in pre, media and post separately, zeroed at all positions.
# Usage: run_t28.sh STEP
#   attr   loc attributions B_all_excl needs, regenerated on this host (GPU); attr_face / attr_audio run
#          the video one and the five audio ones alone (face_emotion needs more than a 24 GB card)
#   masks  B_media_excl rebuilt from them as a check (B_media_excl_check), then B_all_excl (CPU)
#   val    B_all_excl 2% and 5% at all positions, val split, the nine T8 tasks (GPU)
#   test   the size picked on val ($SIZE), at all positions, on T19's fresh test items (GPU)
# Every step is rerun-safe: finished items are skipped.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
R=$ADL_ROOT/runs
A=$R/t11/attr
stems() { for r in "$@"; do echo -n "target_$r random_${r}_s0 random_${r}_s1 random_${r}_s2 "; done; }
T="scene object face_emotion voice_emotion face_sex voice_sex voice_sentence face_age voice_age"
attr_face() { "$PY" -m adl.attribute --task face_emotion --split loc --per-class 50 --tag t11; }
attr_audio() {
  "$PY" -m adl.attribute --task voice_emotion --split loc --per-class 50 --tag t11
  "$PY" -m adl.attribute --task voice_emotion --split loc --per-class 50 --tag t11 --metric answers
  "$PY" -m adl.attribute --task voice_sex --split loc --per-class 75 --tag t11
  "$PY" -m adl.attribute --task voice_age --split loc --per-class 50 --tag t11
  "$PY" -m adl.attribute --task voice_age --split loc --per-class 50 --tag t11 --metric answers
}
case $1 in
  attr) attr_face; attr_audio ;;
  attr_face) attr_face ;;
  attr_audio) attr_audio ;;
  masks)
    "$PY" -m adl.select attr --group media --attr "$A/face_emotion.loc" \
      --exclude "$A/voice_emotion.loc" --exclude-top 0.1 --out "$R/masks/B_media_excl_check"
    "$PY" -c "import numpy as np, sys; a, b = (np.load(f'$R/masks/{d}/target_5.npy') for d in ('B_media_excl', 'B_media_excl_check')); print(f'J(B_media_excl, rebuilt) = {(a & b).sum() / (a | b).sum():.3f}')"
    "$PY" -m adl.select attr --group media --attr "$A/face_emotion.loc" \
      --exclude "$A/voice_emotion.loc" "$A/voice_emotion_answers.loc" "$A/voice_sex.loc" "$A/voice_age.loc" \
      "$A/voice_age_answers.loc" --exclude-top 0.1 --exclude-each-group --out "$R/masks/B_all_excl" ;;
  val)
    WHERE=all ABILITIES=B_all_excl bash scripts/run_eval_masks.sh t28_val_all val "$(stems 2 5)" "$T" \
      "10 10 50 50 75 75 10 50 50" ;;
  test)
    : "${SIZE:?set SIZE to the size picked on val}"
    SKIP="15 10 100 100 75 75 10 50 50" WHERE=all ABILITIES=B_all_excl \
      bash scripts/run_eval_masks.sh t28_test_fresh_all test "$(stems "$SIZE")" "$T" "10 5 100 100 75 75 10 50 100" ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
echo "T28_OK $1"
