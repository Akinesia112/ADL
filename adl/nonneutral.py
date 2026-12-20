"""Exclude neutral from both examples and scores, without changing the original six-way prompt."""
import json
import sys
from pathlib import Path

import numpy as np

from .av_report import MASKS, paths
from .emotion_auc import LABELS, auc_draws, read
from .test_report import N_BOOT, unit

FIVE = [k for k in LABELS if k != "NEU"]


def old(runs, task, name, size=None):
    """size overrides the mask size in av_report.MASKS, e.g. "1" for the 1% B mask."""
    files = [runs / "logit_test_baseline" / f"{task}.test.jsonl",
             *paths(runs, "t14_test_media", MASKS[name][0], size or MASKS[name][1], task)]
    arms = [read(f) for f in files]
    assert all(arm.keys() == arms[0].keys() for arm in arms)
    for key, r in arms[0].items():
        assert all(a[key]["label"] == r["label"] and a[key]["order"] == r["order"] for a in arms)
        yield r["label"], unit(key), [a[key]["option_logits"] for a in arms]


def new(folder, task, name):
    keys = ["intact", name, *(f"{name}_s{i}" for i in range(3))]
    with (folder / f"{task}.jsonl").open() as f:
        for r in map(json.loads, f):
            yield r["label"], r["group"], [dict(zip(r["order"], r["logits"][k])) for k in keys]


def compare(rows):
    items = [(FIVE.index(y), group, [[v[k] for k in FIVE] for v in scores])
             for y, group, scores in rows if y != "NEU"]
    labels, groups, logits = zip(*items)
    uniq, g = np.unique(groups, return_inverse=True)
    n = len(uniq)
    w = np.vstack([np.ones(n), np.random.default_rng(22).multinomial(n, np.full(n, 1/n), size=N_BOOT)])
    x = np.asarray(logits).transpose(1, 0, 2)
    auc = np.stack([auc_draws(labels, m, g, w).mean(1) for m in 5*x - x.sum(2, keepdims=True)])
    delta = auc[1] - auc[2:].mean(0)
    return dict(n=len(items), intact=auc[0, 0], target=auc[1, 0], random=auc[2:, 0].tolist(),
                delta=delta[0], ci=np.percentile(delta[1:], [2.5, 97.5]).tolist())


def main(runs, root):
    out = {}
    for task in ("face_emotion", "voice_emotion", "meld", "cped"):
        out[task] = {}
        for name in ("B", "C", "D", "D1", "E"):
            if name in MASKS and task.endswith("_emotion"):
                rows = old(runs, task, name)
            else:
                rows = new(root / ("joint" if name == "E" else "scores"), task,
                           name + "_media" if name in MASKS else name)
            out[task][name] = compare(rows)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
