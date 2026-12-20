#!/usr/bin/env bash
# T27d: start both sweep streams in the background (scripts/run_sweep.sh); they outlive the terminal.
# Usage: WAIT_PID=<PID of the job now on the card> bash scripts/start_sweep.sh   or NOW=1 to start at once.
# Without WAIT_PID a stream starts as soon as the card has room, which slows the job already on it.
# Rerun-safe: a stream whose process is still alive is left alone.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
[ -n "${WAIT_PID:-}" ] || [ "${NOW:-}" = 1 ] || { echo "set WAIT_PID=<PID of the job on the card>, or NOW=1" >&2; exit 2; }
for s in 1 2; do
  pidfile=$ADL_ROOT/sweep$s.pid
  if [ -s "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "stream $s already running: PID $(cat "$pidfile")"
    continue
  fi
  STREAM=$s nohup bash scripts/run_sweep.sh >> "$ADL_ROOT/sweep$s.log" 2>&1 &
  echo $! > "$pidfile"
  echo "stream $s: PID $! log $ADL_ROOT/sweep$s.log"
done
