#!/usr/bin/env bash
# T27 (docs/test-plan.md): Daily-Omni with the final A, B and C masks at the media tokens, and their
# layer-matched random masks. Needs $ADL_ROOT/data/daily_omni (qa.json and Videos/ from the Hugging Face
# dataset liarliar/Daily-Omni). One model load per part; two parts can run on two hosts at once.
# Usage: run_t27.sh PART
#   1  intact model, A and C targets, A's three random masks, C's first random mask
#   2  B target, B's three random masks, C's other two random masks
#   3  B at 1% (added after parts 1 and 2): target and first random mask
#   4  B at 1%: the other two random masks
# Every part is rerun-safe: finished questions are skipped. NEED sets the VRAM budget in MiB.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1 PYTHONPATH=$PWD
M=$ADL_ROOT/runs/masks
A=$M/A_media_spec B=$M/B_media_excl C=$M/C_media_excl2
run() { bash scripts/gpu_run.sh "${NEED:-22000}" "$ADL_ROOT/venv/bin/python" -u -m adl.daily_omni "$@"; }
case $1 in
  1) run --tag t27_intact
     run --tag t27 --where media --masks "$A/target_5.npy" "$C/target_1.npy" \
       "$A/random_5_s0.npy" "$C/random_1_s0.npy" "$A/random_5_s1.npy" "$A/random_5_s2.npy" ;;
  2) run --tag t27 --where media --masks "$B/target_5.npy" "$B/random_5_s0.npy" "$B/random_5_s1.npy" \
       "$C/random_1_s1.npy" "$B/random_5_s2.npy" "$C/random_1_s2.npy" ;;
  3) run --tag t27 --where media --masks "$B/target_1.npy" "$B/random_1_s0.npy" ;;
  4) run --tag t27 --where media --masks "$B/random_1_s1.npy" "$B/random_1_s2.npy" ;;
  *) echo "unknown part: $1" >&2; exit 2 ;;
esac
