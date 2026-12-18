#!/usr/bin/env bash
# T10: rerun one task with option logits saved, for the bias-robust AUROC metric (adl.logit_report).
# Usage: run_logit.sh TASK PER_CLASS_VAL PER_CLASS_TEST
#   Intact model on val and test, then the B and C 5% target masks and their 3 random masks on test.
#   Results go to runs/logit_{val,test}_baseline/ and runs/logit_test_{B,C}_<stem>/. Rerun-safe.
set -euo pipefail
: "${ADL_ROOT:?set ADL_ROOT to your data root (it holds data/, runs/, hf/ and venv/)}"
TASK=$1 PCV=$2 PCT=$3
cd "$(dirname "$0")/.."
export HF_HOME=$ADL_ROOT/hf HF_HUB_OFFLINE=1
PY=$ADL_ROOT/venv/bin/python
"$PY" -m adl.evaluate --split val --tag logit_val_baseline --tasks "$TASK" --per-class "$PCV"
"$PY" -m adl.evaluate --split test --tag logit_test_baseline --tasks "$TASK" --per-class "$PCT"
ABILITIES="B C" bash scripts/run_eval_masks.sh logit_test test \
  "target_5 random_5_s0 random_5_s1 random_5_s2" "$TASK" "$PCT"
echo "LOGIT_OK $TASK"
