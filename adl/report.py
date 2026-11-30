"""Print one markdown table for a run tag, from its *.summary.json and predictions files.

    python -m adl.report results/runs/baseline

`one-vs-rest WA` is the per-class weighted accuracy (TPR + TNR) / 2 averaged over classes, which is
our reading of HBA's "mean of per-class weighted accuracies (Zadeh et al., 2018)". Its chance level
is 0.5, not 1 / n_options.
"""
import json
import sys
from pathlib import Path

import numpy as np


def one_vs_rest_wa(recs):
    labels = sorted({r["label"] for r in recs})
    y = np.array([r["label"] for r in recs])
    p = np.array([r["pred"] if r["pred"] is not None else "<invalid>" for r in recs])
    return float(np.mean([((p[y == c] == c).mean() + (p[y != c] != c).mean()) / 2 for c in labels]))


def main(run_dir):
    print("| task | n | options | chance | accuracy | balanced acc | one-vs-rest WA | logit acc | invalid | p > chance | s/item | peak GB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for path in sorted(Path(run_dir).glob("*.summary.json")):
        s = json.loads(path.read_text())
        recs = [json.loads(line) for line in open(path.with_name(path.name.replace(".summary.json", ".jsonl")))]
        logit = f"{s['logit_accuracy']:.3f}" if "logit_accuracy" in s else "-"
        print(f"| {s['task']} | {s['n']} | {round(1 / s['chance'])} | {s['chance']:.3f} | {s['accuracy']:.3f} "
              f"| {s['balanced_accuracy']:.3f} | {one_vs_rest_wa(recs):.3f} | {logit} | {s['invalid_rate']:.3f} "
              f"| {s['p_above_chance']:.1e} | {s['sec_per_item']:.2f} | {s.get('peak_mem_gb')} |")


if __name__ == "__main__":
    main(sys.argv[1])
