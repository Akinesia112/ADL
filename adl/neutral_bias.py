"""Fit per-class offsets on CREMA-D scores only. Apply once to RAVDESS scores.

    python -m adl.neutral_bias results/runs > doc/codex/bias.json
    python -m adl.neutral_bias results/runs B=1    # only the named masks, at that size; keys like face_B_1
"""
import json
import sys
from pathlib import Path

import numpy as np

from .av_report import MASKS, SETS, paths
from .emotion_auc import LABELS, read
from .logit_report import scores
from .test_report import N_BOOT, unit


def files(runs, dataset, modality, mask, size=None):
    av, ap, ab, face, voice, p, b = SETS[dataset]
    t, prefix, base = {"face": (face, p, b), "voice": (voice, p, b), "av": (av, ap, ab)}[modality]
    if base == "baseline":
        base = "logit_test_baseline"
    return [runs / base / f"{t}.test.jsonl", *paths(runs, prefix, MASKS[mask][0], size or MASKS[mask][1], t)]


def compare(runs, modality, mask, size=None):
    fit, test = [files(runs, d, modality, mask, size) for d in SETS]
    changes = []
    for src, dst in zip(fit, test):
        train = read(src)
        rows = read(dst)
        assert len(train) == 600 and len(rows) == 576
        assert set(train).isdisjoint(rows)
        ids = sorted(rows)
        bias = scores(train, sorted(train), LABELS).mean(0)
        raw = scores(rows, ids, LABELS)
        order = np.array([[LABELS.index(k) for k in rows[i]["order"]] for i in ids])
        labels = np.array([LABELS.index(rows[i]["label"]) for i in ids])
        rates = []
        for matrix in (raw, raw - bias):
            choice = np.take_along_axis(matrix, order, axis=1).argmax(1)
            pred = order[np.arange(len(order)), choice]
            rates.extend([pred == labels, pred == LABELS.index("NEU")])
        changes.append(np.column_stack(rates))
    actors, g = np.unique([unit(i) for i in ids], return_inverse=True)
    n = len(actors)
    weights = np.random.default_rng(22).multinomial(n, np.full(n, 1/n), size=N_BOOT)[:, g]
    outcomes = {}
    for arm, values in zip(["intact", "target", "random"], [*changes[:2], np.mean(changes[2:], axis=0)]):
        acc, neutral, adjusted, adjusted_neutral = values.mean(0)
        delta = values[:, 2].astype(float) - values[:, 0]
        ci = np.percentile((weights @ delta) / weights.sum(1), [2.5, 97.5])
        outcomes[arm] = dict(acc=acc, neutral=neutral, adjusted=adjusted, adjusted_neutral=adjusted_neutral,
                             gain=adjusted-acc, gain_ci=ci.tolist())
    return outcomes


if __name__ == "__main__":
    sizes = dict(a.split("=") for a in sys.argv[2:])
    print(json.dumps({f"{task}_{m}" + (f"_{s}" if s else ""): compare(Path(sys.argv[1]), task, m, s)
                      for task in ("face", "voice", "av")
                      for m, s in (sizes or dict.fromkeys(("B", "C", "BC"))).items()}, indent=2))
