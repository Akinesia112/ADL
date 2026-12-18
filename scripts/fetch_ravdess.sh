#!/usr/bin/env bash
# T20: RAVDESS speech (Zenodo record 1188976, CC BY-NC-SA 4.0, 12.9 GB) for the new-actor confirmation.
# Gets the takes T20 uses: the audio zip whole (198 MB), and from each actor's video zip only the 44
# video-only takes of the six emotions, by HTTP range (adl.ravdess_fetch, 8 connections; one connection
# runs at about 0.34 MB/s). Then crops the faces and builds data/manifests/ravdess.jsonl.
# Zenodo answers 403 to curl's default User-Agent, so a browser one is sent.
# Rerun-safe: finished downloads are skipped. Logs "RAVDESS_OK ..." at the end.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
D=$ADL_ROOT/data/ravdess
A=Audio_Speech_Actors_01-24.zip
PY=$ADL_ROOT/venv/bin/python
mkdir -p "$D/raw" "$D/audio"
[ -s "$D/raw/$A" ] || { curl -fSL -C - -A "Mozilla/5.0 (X11; Linux x86_64)" --retry 5 --retry-delay 10 \
  -o "$D/raw/$A.part" "https://zenodo.org/api/records/1188976/files/$A/content" && mv "$D/raw/$A.part" "$D/raw/$A"; }
unzip -q -o "$D/raw/$A" -d "$D/audio"
CUDA_VISIBLE_DEVICES="" "$PY" -m adl.ravdess_fetch --root "$D" --workers 8
CUDA_VISIBLE_DEVICES="" "$PY" -m adl.ravdess_prep --root "$D"
CUDA_VISIBLE_DEVICES="" "$PY" -m adl.manifest --only ravdess
echo "RAVDESS_OK audio $(ls "$D"/audio/Actor_*/03-01-*.wav | wc -l) faces $(ls "$D"/face/02-01-*.mp4 | wc -l)"
