#!/usr/bin/env bash
# Usage: gpu_run.sh NEED_MIB command [args...]
# Waits until a GPU on this host has NEED_MIB free on two checks 15 s apart, then runs the
# command pinned to the least-busy such card, with ADL_MEM_BUDGET_MB set so PyTorch caps itself.
# Exit code 75 from the command (CUDA OOM because another user filled the card) puts the job
# back in the queue; the Python jobs resume where they stopped.
# A lock file makes these GPU jobs run one at a time, so their total VRAM stays within one budget.
set -uo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
NEED=$1
shift
LOCK=${ADL_LOCK:-$ADL_ROOT/gpu.lock}
log() { echo "$(date '+%F %T') $*"; }

pick() {  # prints "index uuid free_mib util" of the least-busy card with NEED free, or nothing
  nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
    awk -F', ' -v need="$NEED" '$4-$3 >= need {print $1, $2, $4-$3, $5}' | sort -k4,4n -k3,3nr | head -1
}

exec 9>"$LOCK"
log "queued (need ${NEED} MiB): $*"
flock 9
while :; do
  second=""
  if [ -n "$(pick)" ]; then
    sleep 15
    second=$(pick)
  fi
  if [ -z "$second" ]; then
    sleep 60
    continue
  fi
  read -r idx uuid free util <<<"$second"
  log "start on GPU $idx $uuid (${free} MiB free, ${util}% util), budget ${NEED} MiB"
  # Pin by UUID: on mixed-card hosts CUDA's default device order is not nvidia-smi's order.
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$uuid ADL_MEM_BUDGET_MB=$NEED "$@"
  code=$?
  [ "$code" -eq 75 ] || { log "exit $code"; exit "$code"; }
  log "CUDA OOM on GPU $idx, waiting for another card"
  sleep 60
done
