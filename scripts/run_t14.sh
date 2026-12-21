#!/usr/bin/env bash
# T14 (docs/test-plan.md): is there a face-only part at the video tokens?
# Usage: run_t14.sh STEP
#   masks   B_media / C_media: T11 attribution on the media tokens only (CPU; needs runs/t11/attr on this host)
#   masks_A A_media / A_media_spec (T15): scene, and scene minus object, on the image tokens (CPU)
#   masks_B16 B_media_spec / B_media_excl (T16): face minus voice, and face without the neurons that
#             matter most for voice, each on its own media tokens (CPU)
#   masks_C17 C_media_excl (T17): voice without the neurons that matter most for face (CPU)
#   attr_C18  T18 attributions on the loc split: voice_sex, voice_age, and voice_age's "answers at all" (GPU)
#   masks_C18 C_media_excl2 (T18): voice without the neurons that matter most for face, voice_sex,
#             voice_age, or answering voice_age at all (CPU; needs all five attributions on this host)
#   check   adl.where_check: the media / post hooks touch exactly those positions (GPU)
#   val_b, val_sweep, val_rest   T14 val runs, one model load per (where, mask family); queue under gpu_run.sh
#   val_A   T15 val runs (A_media, A_media_spec) and the val baselines with option scores they need
#   val_B16 T16 val runs (B_media_spec, B_media_excl; 1%, 5%)
#   val_C17, val_C18  T17 / T18 val runs for C, on the six audio-side and control tasks
#   test    test confirmation for the families named in $FAMILIES ("B_media:1 ..."), all T8 tasks
#   masks_BC  T20: the union of B_media_excl 5% and C_media_excl2 1% (run test with FAMILIES="BC_media:u")
#   av      T21: video+audio emotion on CREMA-D test (PART=1/2 splits it over two cards)
#   rav     T20b: B, C and B+C on RAVDESS after scripts/fetch_ravdess.sh (PART=1/2 splits it over two cards)
#   b1_av, b1_rav  B_media_excl at 1% on the CREMA-D video+audio task (T21) and on RAVDESS (T20b)
#   t29, t29_rav   T29: B_media_excl 1% on the video+audio task zeroed on the video tokens only, CREMA-D / RAVDESS
#           For these four, PART=1 runs the target and the first random mask, PART=2 the other two.
#           The intact runs already exist (t21_test_baseline, t20_rav_baseline).
#   test_fresh  T19: the same on test items no T18 test run used, with the intact model on those items
# Every step is rerun-safe: finished items are skipped.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
R=$ADL_ROOT/runs
stems() { for r in "$@"; do echo -n "target_$r random_${r}_s0 random_${r}_s1 random_${r}_s2 "; done; }
V="face_emotion voice_emotion scene" P="50 50 10"
RT="rav_face_emotion rav_voice_emotion rav_face_sex rav_voice_sex rav_voice_sentence rav_face_intensity rav_voice_intensity rav_av_emotion"
RP="96 96 75 75 75 100 100 96"
case $1 in
  masks)
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/face_emotion.loc" --out "$R/masks/B_media"
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/voice_emotion.loc" --out "$R/masks/C_media" ;;
  masks_A)  # T15: A at the image tokens, and scene minus object there
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/scene.loc" --out "$R/masks/A_media"
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/scene.loc" --minus "$R/t11/attr/object.loc" \
      --out "$R/masks/A_media_spec" ;;
  masks_B16)  # T16: the T15 recipe for B, face at the video tokens minus voice at the audio tokens
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/face_emotion.loc" \
      --minus "$R/t11/attr/voice_emotion.loc" --out "$R/masks/B_media_spec"
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/face_emotion.loc" \
      --exclude "$R/t11/attr/voice_emotion.loc" --exclude-top 0.1 --out "$R/masks/B_media_excl" ;;
  masks_C17)  # T17: the T16 recipe for C
    "$PY" -m adl.select attr --group media --attr "$R/t11/attr/voice_emotion.loc" \
      --exclude "$R/t11/attr/face_emotion.loc" --exclude-top 0.1 --out "$R/masks/C_media_excl" ;;
  attr_C18)
    "$PY" -m adl.attribute --task voice_age --split loc --per-class 50 --tag t11
    "$PY" -m adl.attribute --task voice_age --split loc --per-class 50 --tag t11 --metric answers
    "$PY" -m adl.attribute --task voice_sex --split loc --per-class 75 --tag t11 ;;
  masks_C18)
    A=$R/t11/attr
    "$PY" -m adl.select attr --group media --attr "$A/voice_emotion.loc" --exclude "$A/face_emotion.loc" \
      "$A/voice_sex.loc" "$A/voice_age.loc" "$A/voice_age_answers.loc" --exclude-top 0.1 --out "$R/masks/C_media_excl2" ;;
  masks_BC)  # T20: B and C zeroed together
    "$PY" -m adl.select union --masks "$R/masks/B_media_excl/target_5.npy" "$R/masks/C_media_excl2/target_1.npy" \
      --out "$R/masks/BC_media" ;;
  av)  # T21: the video+audio emotion task on the CREMA-D test split: the intact model, then B, C and B+C.
    # PART=1 and PART=2 split the 13 runs over two cards (7 and 6); no PART runs all of them.
    ev() { WHERE=media ABILITIES=$1 bash scripts/run_eval_masks.sh t21_test_media test "$2" av_emotion 100; }
    case ${PART:-all} in  # ;;& goes on to the next pattern, so "all" runs both parts
      1|all)
        "$PY" -m adl.evaluate --split test --tag t21_test_baseline --tasks av_emotion --per-class 100
        ev B_media_excl "$(stems 5)"; ev BC_media "target_u random_u_s0" ;;&
      2|all) ev C_media_excl2 "$(stems 1)"; ev BC_media "random_u_s1 random_u_s2" ;;
    esac ;;
  rav)  # T20b: RAVDESS (24 new actors): the intact model, then B, C and B+C with their random masks.
    # PART=1 and PART=2 split the 13 runs over two cards (7 and 6); no PART runs all of them.
    ev() { WHERE=media ABILITIES=$1 bash scripts/run_eval_masks.sh t20_rav_media test "$2" "$RT" "$RP"; }
    case ${PART:-all} in  # ;;& goes on to the next pattern, so "all" runs both parts
      1|all)
        # shellcheck disable=SC2086
        "$PY" -m adl.evaluate --split test --tag t20_rav_baseline --tasks $RT --per-class $RP
        ev B_media_excl "$(stems 5)"; ev BC_media "target_u random_u_s0" ;;&
      2|all) ev C_media_excl2 "$(stems 1)"; ev BC_media "random_u_s1 random_u_s2" ;;
    esac ;;
  b1_av|b1_rav|t29|t29_rav)  # B at 1%, the size the paper reports
    case ${PART:?set PART=1 or PART=2} in 1) S="target_1 random_1_s0" ;; 2) S="random_1_s1 random_1_s2" ;; esac
    ev() { WHERE=$1 ABILITIES=B_media_excl bash scripts/run_eval_masks.sh "$2" test "$S" "$3" "$4"; }
    case $1 in
      b1_av) ev media t21_test_media av_emotion 100 ;;
      b1_rav) ev media t20_rav_media "$RT" "$RP" ;;
      t29) ev video t29_test_video av_emotion 100 ;;
      t29_rav) ev video t29_rav_video rav_av_emotion 96 ;;
    esac ;;
  check)
    "$PY" -m adl.where_check ;;
  val_b)  # B_media 1%, 5%
    WHERE=media ABILITIES=B_media bash scripts/run_eval_masks.sh t14_val_media val "$(stems 1 5)" "$V" "$P" ;;
  val_sweep)  # the sizes added after B_media 1% (T14 追加項目), face and voice only
    WHERE=media ABILITIES=B_media bash scripts/run_eval_masks.sh t14_val_media val "$(stems 0.5 0.25 0.1)" "face_emotion voice_emotion" "50 50" ;;
  val_rest)
    WHERE=media ABILITIES=C_media bash scripts/run_eval_masks.sh t14_val_media val "$(stems 1 5)" "$V" "$P"
    WHERE=media ABILITIES=B_attr bash scripts/run_eval_masks.sh t14_val_media val "$(stems 1)" "face_emotion voice_emotion" "50 50"
    WHERE=post ABILITIES=B_attr bash scripts/run_eval_masks.sh t14_val_post val "$(stems 1)" "face_emotion voice_emotion" "50 50"
    WHERE=all ABILITIES=B_media bash scripts/run_eval_masks.sh t14_val_all val "$(stems 1 5)" "$V" "$P"
    "$PY" -m adl.evaluate --split val --tag logit_val_baseline --tasks scene --per-class 10 ;;
  val_A)  # T15
    T="scene object voice_emotion voice_sentence voice_sex" PA="10 10 50 10 75"
    "$PY" -m adl.evaluate --split val --tag logit_val_baseline --tasks scene object voice_sentence voice_sex \
      --per-class 10 10 10 75
    for X in A_media A_media_spec; do
      WHERE=media ABILITIES=$X bash scripts/run_eval_masks.sh t15_val_media val "$(stems 1 5)" "$T" "$PA"
    done ;;
  val_B16)
    for X in B_media_excl B_media_spec; do
      WHERE=media ABILITIES=$X bash scripts/run_eval_masks.sh t16_val_media val "$(stems 1 5)" "$V" "$P"
    done ;;
  val_C17)  # C_media keeps T14's prefix, so T14's own C_media step finds these items done
    T="voice_emotion face_emotion scene voice_sex voice_sentence voice_age" PC="50 50 10 75 10 50"
    WHERE=media ABILITIES=C_media_excl bash scripts/run_eval_masks.sh t17_val_media val "$(stems 1 5)" "$T" "$PC"
    WHERE=media ABILITIES=C_media bash scripts/run_eval_masks.sh t14_val_media val "$(stems 1 5)" "$T" "$PC" ;;
  val_C18)
    T="voice_emotion face_emotion scene voice_sex voice_sentence voice_age" PC="50 50 10 75 10 50"
    WHERE=media ABILITIES=C_media_excl2 bash scripts/run_eval_masks.sh t18_val_media val "$(stems 1 5)" "$T" "$PC" ;;
  test)
    T="scene object face_emotion voice_emotion face_sex voice_sex voice_sentence face_age voice_age"
    P="15 10 100 100 75 75 10 50 50"
    for f in $FAMILIES; do
      WHERE=media ABILITIES=${f%%:*} bash scripts/run_eval_masks.sh t14_test_media test "$(stems "${f##*:}")" "$T" "$P"
    done ;;
  test_fresh)  # T19: the families in $FAMILIES on test items no T18 test run used, plus the intact model there
    T="scene object face_emotion voice_emotion face_sex voice_sex voice_sentence face_age voice_age"
    P="10 5 100 100 75 75 10 50 100" S="15 10 100 100 75 75 10 50 50"
    # shellcheck disable=SC2086
    "$PY" -m adl.evaluate --split test --tag t19_test_fresh_baseline --tasks $T --per-class $P --skip-per-class $S
    for f in $FAMILIES; do
      SKIP=$S WHERE=media ABILITIES=${f%%:*} bash scripts/run_eval_masks.sh t19_test_fresh test "$(stems "${f##*:}")" "$T" "$P"
    done ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
echo "T14_OK $1"
