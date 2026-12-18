#!/usr/bin/env bash
# Usage: HOST=<machine> ADL_ROOT=<its data root> pull_results.sh PREFIX...
# Copies runs/PREFIX* (predictions, summaries, reports) from that machine into results/runs/.
# Only the named prefixes are copied: a full sync once replaced committed results with stale partial
# copies. Raw activation and attribution dumps (acts/, attr/) are skipped.
set -euo pipefail
: "${HOST:?set HOST to the machine that holds the runs}"
: "${ADL_ROOT:?set ADL_ROOT to the data root on that machine}"
[ $# -gt 0 ] || { echo "usage: HOST=... ADL_ROOT=... $0 PREFIX..." >&2; exit 2; }
DST=$(cd "$(dirname "$0")/.." && pwd)/results/runs
for p in "$@"; do
  rsync -a --exclude 'acts/' --exclude 'attr/' "$HOST:$ADL_ROOT/runs/$p*" "$DST/"
done
echo "pulled $* into $DST"
