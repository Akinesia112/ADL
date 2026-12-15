#!/usr/bin/env bash
# Usage: pin_run.sh GPU_UUID NEED_MIB command [args...]
# Like gpu_run.sh, but always on the one card GPU_UUID, with no lock. Two of our queues can then
# share one cml30 card (lab rule: one cml30 card at a time) without either moving to a second card
# after a CUDA OOM: exit code 75 waits and retries on the same card.
set -uo pipefail
UUID=$1 NEED=$2
shift 2
log() { echo "$(date '+%F %T') $*"; }
free_mib() {
  nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv,noheader,nounits |
    awk -F', ' -v u="$UUID" '$1 == u {print $3 - $2}'
}

log "queued on $UUID (need ${NEED} MiB): $*"
while :; do
  f=$(free_mib)
  [ -n "$f" ] || { log "no card $UUID on this host"; exit 2; }
  if [ "$f" -lt "$NEED" ]; then sleep 60; continue; fi
  sleep 15
  f=$(free_mib)
  [ "$f" -ge "$NEED" ] || continue
  log "start on $UUID (${f} MiB free), budget ${NEED} MiB"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID ADL_MEM_BUDGET_MB=$NEED "$@"
  code=$?
  [ "$code" -eq 75 ] || { log "exit $code"; exit "$code"; }
  log "CUDA OOM on $UUID, waiting for room on the same card"
  sleep 60
done
