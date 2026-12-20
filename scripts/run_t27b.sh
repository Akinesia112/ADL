#!/usr/bin/env bash
# T27b (docs/test-plan.md): is the 10% exclusion threshold of B_media_excl / C_media_excl2 tuned?
# The same masks with --exclude-top 0.05 and 0.2, on the T16/T18 test items, zeroed only at the media tokens.
# Usage: run_t27b.sh STEP   (with ADL_ROOT set, as for every other script)
#   masks   B_media_excl_top{5,20} and C_media_excl2_top{5,20} (CPU; needs the five attributions under
#           runs/t11/attr, from the attr-t11 release). The 10% versions are the committed B_media_excl / C_media_excl2.
#   repro   the 10% target masks in $FAMILIES ("B_media_excl:5 ..."), again on this machine, to compare item by
#           item with the committed t14_test_media_* runs (adl.t27b_report section 1)
#   repro_all  the same with the 3 random masks too, for a family whose check fell below 98% agreement
#   test    the families in $FAMILIES ("B_media_excl_top5:5 ..."): target + 3 layer-matched random masks,
#           T8's nine tasks with T16/T18's item counts
# Every step is rerun-safe: finished items are skipped.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
R=$ADL_ROOT/runs
A=$R/t11/attr
T="scene object face_emotion voice_emotion face_sex voice_sex voice_sentence face_age voice_age"
P="15 10 100 100 75 75 10 50 50"
stems() { for r in "$@"; do echo -n "target_$r random_${r}_s0 random_${r}_s1 random_${r}_s2 "; done; }
ev() {  # ev TAG_PREFIX MASK_DIR "STEMS"
  local masks=()
  for s in $3; do masks+=("$R/masks/$2/$s.npy"); done
  # shellcheck disable=SC2086
  "$PY" -m adl.evaluate --split test --tag "$1_$2" --where media \
    --tasks $T --per-class $P --masks "${masks[@]}"
}
case $1 in
  masks)
    for x in 5 20; do
      top=$(awk -v x="$x" 'BEGIN { print x / 100 }')
      "$PY" -m adl.select attr --group media --attr "$A/face_emotion.loc" \
        --exclude "$A/voice_emotion.loc" --exclude-top "$top" --out "$R/masks/B_media_excl_top$x"
      "$PY" -m adl.select attr --group media --attr "$A/voice_emotion.loc" --exclude "$A/face_emotion.loc" \
        "$A/voice_sex.loc" "$A/voice_age.loc" "$A/voice_age_answers.loc" --exclude-top "$top" \
        --out "$R/masks/C_media_excl2_top$x"
    done ;;
  repro)
    for f in $FAMILIES; do ev t27_repro "${f%%:*}" "target_${f##*:}"; done ;;
  repro_all)  # the 10% target and its 3 random masks on this machine (C, after its check fell below 98%)
    for f in $FAMILIES; do ev t27_repro "${f%%:*}" "$(stems "${f##*:}")"; done ;;
  test)
    for f in $FAMILIES; do ev t27_test_media "${f%%:*}" "$(stems "${f##*:}")"; done ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
echo "T27b_OK $1"
