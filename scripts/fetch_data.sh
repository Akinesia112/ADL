#!/usr/bin/env bash
# Download CREMA-D (audio, video, metadata) and Places365 val_256 into $ADL_ROOT/data.
# Idempotent: finished files are skipped, partial downloads are redone.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"

DATA=${DATA:-$ADL_ROOT/data}
RAW=https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master
MEDIA=https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master
PLACES=http://data.csail.mit.edu/places/places365

fetch() {  # fetch URL OUT
  [ -s "$2" ] && return 0
  curl -fsSL --retry 5 --retry-delay 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}
export -f fetch

C="$DATA/cremad"
mkdir -p "$C/AudioWAV" "$C/VideoFlash" "$DATA/places365"

for f in SentenceFilenames.csv VideoDemographics.csv processedResults/summaryTable.csv; do
  fetch "$RAW/$f" "$C/$(basename "$f")"
done

tail -n +2 "$C/SentenceFilenames.csv" | cut -d, -f2 | tr -d '"\r' > "$C/clips.txt"
sed "s|.*|$MEDIA/AudioWAV/&.wav $C/AudioWAV/&.wav|" "$C/clips.txt" \
  | xargs -P 16 -n 2 bash -c 'fetch "$0" "$1"'
sed "s|.*|$MEDIA/VideoFlash/&.flv $C/VideoFlash/&.flv|" "$C/clips.txt" \
  | xargs -P 16 -n 2 bash -c 'fetch "$0" "$1"'

P="$DATA/places365"
fetch "$PLACES/filelist_places365-standard.tar" "$P/filelist.tar"
fetch "$PLACES/val_256.tar" "$P/val_256.tar"
[ -s "$P/categories_places365.txt" ] || tar -xf "$P/filelist.tar" -C "$P"
[ -d "$P/val_256" ] && [ "$(ls "$P/val_256" | wc -l)" -eq 36500 ] || tar -xf "$P/val_256.tar" -C "$P"

O="$DATA/caltech101"
mkdir -p "$O"
fetch "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1" "$O/caltech-101.zip"
[ -d "$O/101_ObjectCategories" ] || {
  unzip -q -o "$O/caltech-101.zip" -x "__MACOSX/*" -d "$O"
  tar -xzf "$O/caltech-101/101_ObjectCategories.tar.gz" -C "$O"
}

echo "wav $(ls "$C/AudioWAV" | grep -c '\.wav$')  flv $(ls "$C/VideoFlash" | grep -c '\.flv$')  places $(ls "$P/val_256" | wc -l)  objects $(ls "$O/101_ObjectCategories" | wc -l)"
echo FETCH_OK
