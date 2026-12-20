#!/usr/bin/env bash
# T27d size sweep (docs/size-sweep.md): A_media_spec, B_media_excl and C_media_excl2 at more mask sizes,
# zeroed at the media tokens, on the T8 test items exactly as their 1% / 5% runs (run_t14.sh test).
# Usage: STREAM=1|2 [SIZES="10 0.25 1 2 0.1 0.5 20"] [FAMILIES=...] [WAIT_PID=<pid>] run_sweep.sh
#   Two streams share one card. Stream 1 runs each size's target and random seed 0, stream 2 seeds 1 and 2,
#   so both finish a size at about the same time, and stream 1 alone already gives a one-seed G.
#   Sizes run in the order given, which is their priority. Each stream takes its own GPU lock.
#   WAIT_PID: wait until that process (another job on this card) has exited before the first job.
#   A failed job is logged and the stream goes on; every step is rerun-safe (finished items are skipped).
set -uo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
: "${STREAM:?set STREAM to 1 or 2}"
cd "$(dirname "$0")/.."
SIZES=${SIZES:-"10 0.25 1 2 0.1 0.5 20"}  # 1%: only A and B, which have it on val only
FAMILIES=${FAMILIES:-"B_media_excl C_media_excl2 A_media_spec"}
NEED=${NEED:-21504}  # MiB per job: two jobs fit on a 46 GB L40
T="scene object face_emotion voice_emotion face_sex voice_sex voice_sentence face_age voice_age"
P="15 10 100 100 75 75 10 50 50"
export ADL_LOCK=$ADL_ROOT/gpu.stream$STREAM.lock
log() { echo "$(date '+%F %T') [stream $STREAM] $*"; }

if [ -n "${WAIT_PID:-}" ]; then
  log "waiting for PID $WAIT_PID to exit"
  # kill -0 fails on another user's process (EPERM), so /proc decides there
  while kill -0 "$WAIT_PID" 2>/dev/null || [ -d "/proc/$WAIT_PID" ]; do sleep "${WAIT_POLL:-60}"; done
fi
for r in $SIZES; do
  case $STREAM in
    1) stems="target_$r random_${r}_s0" ;;
    2) stems="random_${r}_s1 random_${r}_s2" ;;
    *) echo "STREAM must be 1 or 2" >&2; exit 2 ;;
  esac
  for X in $FAMILIES; do
    todo=""  # masks whose runs are already committed (C 1%, every 5%) are not run again
    for s in $stems; do [ -d "results/runs/t14_test_media_${X}_$s" ] || todo+="$s "; done
    if [ -z "$todo" ]; then log "skip $X $r% (already in results/runs)"; continue; fi
    log "start $X $r% ($todo)"
    if bash scripts/gpu_run.sh "$NEED" env WHERE=media ABILITIES="$X" \
        bash scripts/run_eval_masks.sh t14_test_media test "$todo" "$T" "$P"; then
      log "done $X $r%"
    else
      log "FAILED $X $r% (exit $?); rerun this stream later to finish it"
    fi
  done
done
log "SWEEP_STREAM_DONE"
