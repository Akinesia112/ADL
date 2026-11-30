"""T10 numbers in one place (docs/test-plan.md, T10).
    python -m adl.t10_report results/runs
1. Bias-robust G_AUROC of the B and C 5% masks on the emotion tasks, test split.
2. Validation G (accuracy and AUROC) of the masks re-selected without the length confound.
3. voice_age G scored two ways: the parsed answer, and the first-step option logit, which never refuses.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

from . import logit_report


def records(runs, run, task, split, per_class=None):
    """Per-item records; with per_class, the first n of each label in file order (the evaluated prefix)."""
    seen, out = collections.Counter(), {}
    for r in map(json.loads, open(Path(runs) / run / f"{task}.{split}.jsonl")):
        if per_class is None or seen[r["label"]] < per_class:
            out[r["id"]] = r
            seen[r["label"]] += 1
    return out


def g(runs, target, randoms, task, split, key="pred", per_class=None):
    """Accuracy G in points (mean random accuracy - target accuracy), and the per-seed values."""
    t = records(runs, target, task, split, per_class)
    ids = sorted(t)
    acc = lambda d: np.mean([d[i][key] == d[i]["label"] for i in ids])
    per_seed = [100 * (acc(records(runs, r, task, split, per_class)) - acc(t)) for r in randoms]
    return float(np.mean(per_seed)), per_seed


def main(runs):
    seeds = lambda prefix: [f"{prefix}_s{k}" for k in range(3)]
    print("== 1. test G_AUROC, B and C 5%")
    for task in ["face_emotion", "voice_emotion"]:
        for x in "BC":
            logit_report.main(runs, task, "test", "logit_test_baseline",
                              f"logit_test_{x}_target_5", f"logit_test_{x}_random_5_s*")
    print("\n== 2. val G of re-selected masks (5%, 3 seeds)")
    for task in ["voice_emotion", "face_emotion"]:
        for x in ["B", "B_resid", "B_modal", "C", "C_resid", "C_modal"]:
            pre = f"t10_val_{x}"
            if not all((Path(runs) / r / f"{task}.val.jsonl").exists()
                       for r in [f"{pre}_target_5"] + seeds(f"{pre}_random_5")):
                print(f"  {task} {x}: not run")
                continue
            G, per = g(runs, f"{pre}_target_5", seeds(f"{pre}_random_5"), task, "val")
            print(f"  {task} {x:8s} G {G:+5.1f}  per seed {np.round(per, 1)}")
            logit_report.main(runs, task, "val", "logit_val_baseline", f"{pre}_target_5", f"{pre}_random_5_s*")
    print("\n== 2b. test G_AUROC on voice_emotion of the re-selected B masks (accuracy G: adl.test_report)")
    for x in ["B_modal", "B_resid"]:
        logit_report.main(runs, "voice_emotion", "test", "logit_test_baseline",
                          f"test_{x}_target_5", f"test_{x}_random_5_s*")
    print("\n== 3. voice_age, test, 50 per class: parsed answer vs first-step option logit")
    for x in "ABC":
        for key in ["pred", "logit_pred"]:
            G, per = g(runs, f"test_{x}_target_5", seeds(f"test_{x}_random_5"), "voice_age", "test", key, 50)
            print(f"  {x} 5% {key:10s} G {G:+5.1f}  per seed {np.round(per, 1)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
