#!/usr/bin/env bash
# Stop our experiment processes on this host (launcher, run scripts, Python jobs).
# Matching is on the process command line, so the calling shell and this script are excluded;
# a plain `pkill -f` over ssh matches the ssh command itself and kills it.
set -uo pipefail
me=$$
parent=$PPID
grand=$(ps -o ppid= -p "$parent" | tr -d ' ')
ps -u "$(id -un)" -o pid=,args= | while read -r pid args; do
  case "$pid" in "$me"|"$parent"|"$grand") continue ;; esac
  case "$args" in
    *scripts/gpu_run.sh*|*scripts/run_*.sh*|*"-m adl."*) echo "stop $pid $args" | cut -c1-120; kill "$pid" ;;
  esac
done
