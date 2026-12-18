#!/usr/bin/env bash
# T11 (docs/test-plan.md): B masks built from the task itself or from the answer position.
# Usage: run_t11.sh STEP
#   attr_face    B_attr: attribution on face_emotion, loc split, 50 per class
#   attr_voice   C_attr: the same on voice_emotion (calibration of the method)
#   last_task    B_last_task: Welch t on the last prompt token under the face_emotion prompt, 100 per class
#   last_desc    B_last_desc: Welch t on the last prompt token of the original describe capture (CPU only)
# T12, the same for A (scene):
#   attr_scene   A_attr: attribution on scene, loc split, 15 per class
#   attr_object  attribution on object, loc split, 15 per class (input for spec_A)
#   spec_A       A_spec: z(scene) - z(object) attribution (CPU only, needs both attributions)
#   last_desc_A  A_last_desc: Welch t on the last prompt token, describe_scene vs describe_object (CPU only)
# Masks go to runs/masks/<name>/; masks.json is written last. Every step is rerun-safe.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
R=$ADL_ROOT/runs
case $1 in
  attr_face)
    "$PY" -m adl.attribute --task face_emotion --split loc --per-class 50 --tag t11
    "$PY" -m adl.select attr --attr "$R/t11/attr/face_emotion.loc" --out "$R/masks/B_attr" ;;
  attr_voice)
    "$PY" -m adl.attribute --task voice_emotion --split loc --per-class 50 --tag t11
    "$PY" -m adl.select attr --attr "$R/t11/attr/voice_emotion.loc" --out "$R/masks/C_attr" ;;
  last_task)
    "$PY" -m adl.capture --task face_emotion --split loc --per-class 100 --tag t11
    "$PY" -m adl.select welch --stat last --target "$R/t11/acts/face_emotion.loc:emotion!=NEU" \
      --control "$R/t11/acts/face_emotion.loc:emotion=NEU" --out "$R/masks/B_last_task" ;;
  last_desc)
    "$PY" -m adl.select welch --stat last --target "$R/loc/acts/describe_face.loc:emotion!=NEU" \
      --control "$R/loc/acts/describe_face.loc:emotion=NEU" --out "$R/masks/B_last_desc" ;;
  attr_scene)
    "$PY" -m adl.attribute --task scene --split loc --per-class 15 --tag t11
    "$PY" -m adl.select attr --attr "$R/t11/attr/scene.loc" --out "$R/masks/A_attr" ;;
  attr_object)
    "$PY" -m adl.attribute --task object --split loc --per-class 15 --tag t11 ;;
  spec_A)
    "$PY" -m adl.select attr --attr "$R/t11/attr/scene.loc" --minus "$R/t11/attr/object.loc" --out "$R/masks/A_spec" ;;
  last_desc_A)
    "$PY" -m adl.select welch --stat last --target "$R/loc/acts/describe_scene.loc" \
      --control "$R/loc/acts/describe_object.loc" --out "$R/masks/A_last_desc" ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
echo "T11_OK $1"
