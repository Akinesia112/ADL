#!/usr/bin/env bash
# T5 + T6: capture localizer activations on the loc split (one fixed descriptive prompt),
# then Welch-t masks for A (scenes vs objects), B (emotional vs neutral faces) and
# C (emotional vs neutral voices). Every step is rerun-safe.
set -euo pipefail
cd /tmp2/rayhuang/adl/repo
export HF_HOME=/tmp2/rayhuang/adl/hf HF_HUB_OFFLINE=1
PY=/tmp2/rayhuang/adl/venv/bin/python
R=/tmp2/rayhuang/adl/runs
ACTS=$R/loc/acts

"$PY" -m adl.capture --task describe_scene --split loc --tag loc
"$PY" -m adl.capture --task describe_object --split loc --tag loc
"$PY" -m adl.capture --task describe_voice --split loc --per-class 300 --tag loc
"$PY" -m adl.capture --task describe_face --split loc --per-class 300 --tag loc

"$PY" -m adl.select welch --target "$ACTS/describe_scene.loc" --control "$ACTS/describe_object.loc" --out "$R/masks/A"
"$PY" -m adl.select welch --target "$ACTS/describe_face.loc:emotion!=NEU" \
  --control "$ACTS/describe_face.loc:emotion=NEU" --out "$R/masks/B"
"$PY" -m adl.select welch --target "$ACTS/describe_voice.loc:emotion!=NEU" \
  --control "$ACTS/describe_voice.loc:emotion=NEU" --out "$R/masks/C"
echo LOCALIZE_OK
