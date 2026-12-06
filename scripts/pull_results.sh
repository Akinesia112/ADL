#!/usr/bin/env bash
# Copy predictions, summaries, manifest stats and logs from the lab server into results/.
# Raw activation and attribution dumps (runs/*/acts/, runs/*/attr/) stay on the server.
set -euo pipefail
HOST=${HOST:-cml30}
SRC=/tmp2/rayhuang/adl
DST=$(cd "$(dirname "$0")/.." && pwd)/results
mkdir -p "$DST"
rsync -a --exclude 'acts/' --exclude 'attr/' "$HOST:$SRC/runs/" "$DST/runs/"
rsync -a "$HOST:$SRC/data/manifests/stats.json" "$DST/manifest_stats.json"
rsync -a "$HOST:$SRC/logs/" "$DST/logs/$HOST/"
echo "pulled into $DST"
