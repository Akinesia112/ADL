#!/usr/bin/env bash
# Usage: when.sh FILE command [args...]
# Waits until FILE exists and is non-empty, then runs the command (for jobs that need an
# earlier job's output; gpu_run.sh's lock alone does not order queued jobs).
set -euo pipefail
FILE=$1
shift
until [ -s "$FILE" ]; do sleep 60; done
exec "$@"
