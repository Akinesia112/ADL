"""T22: do class scores still separate emotions when generated answers collapse to neutral?

    python -m adl.emotion_auc results/runs > doc/codex/t22_auc.json
    python -m adl.emotion_auc results/runs B=1 C=1 face_emotion voice_emotion

Extra arguments are optional. NAME=SIZE runs only the named masks of av_report.MASKS, at that size,
with output keys such as "B_1". Other words keep only those tasks (fresh_* for the T19 items).

All estimates and paired actor-bootstrap intervals are in points. The effect is
target minus mean random, i.e. the sign used on the site. The primary score is
the option logit minus the mean of the other logits, as in adl.logit_report.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .av_report import MASKS, SETS, paths
from .logit_report import scores
from .test_report import N_BOOT, unit

LABELS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]


def auc_draws(y, scores, groups, weights):
    """OvR AUROCs [draw, class] for integer y, scores [item, class], group IDs and weights [draw, group].

    For each positive, count sampled negatives with lower score plus half the
    ties. A draw missing positives or negatives returns NaN for that class.
    """
    y, scores, groups, weights = map(np.asarray, (y, scores, groups, weights))
    result = np.full((len(weights), scores.shape[1]), np.nan)
    for j, s in enumerate(scores.T):
        pos = y == j
        neg = np.flatnonzero(~pos)
        neg = neg[np.argsort(s[neg])]
        left = np.searchsorted(s[neg], s[pos], side="left")
        right = np.searchsorted(s[neg], s[pos], side="right")
        counts = np.zeros((len(weights), len(neg) + 1))
        np.cumsum(weights[:, groups[neg]], axis=1, out=counts[:, 1:])
        wp = weights[:, groups[pos]]
        wins = ((counts[:, left] + counts[:, right]) * wp).sum(axis=1) / 2
        pairs = wp.sum(axis=1) * counts[:, -1]
        np.divide(wins, pairs, out=result[:, j], where=pairs > 0)
    return result


def read(path):
    rows = {}
    with path.open() as f:
        for row in map(json.loads, f):
            key = row["id"]
            if key in rows or "error" in row or sorted(row["order"]) != LABELS:
                raise ValueError(f"{path}: duplicate, error or wrong options at {key}")
            rows[key] = row
    return rows


def measure(rows, logits, ids, y, groups, weights):
    lg = scores(logits, ids, LABELS)
    if not np.isfinite(lg).all():
        raise ValueError("Non-finite option logits")
    k = len(LABELS)
    centered = (k * lg - lg.sum(axis=1, keepdims=True)) / (k - 1)
    auc = auc_draws(y, centered, groups, weights)
    prob_auc = auc_draws(y, softmax(lg, axis=1), groups, weights)
    pred = np.array([rows[i]["pred"] for i in ids], dtype=object)
    item_weights = weights[:, groups]
    rates = np.stack([pred == np.array(LABELS)[y], pred == "NEU", np.array([p is None for p in pred])], axis=1)
    rate_draws = (item_weights @ rates) / item_weights.sum(axis=1, keepdims=True)
    return np.column_stack([rate_draws, auc.mean(1), prob_auc.mean(1), auc])


def compare(runs, task, base, prefix, mask, size=None):
    reference = read(runs / base / f"{task}.test.jsonl")
    ids = sorted(reference)
    logit_base = "logit_test_baseline" if base == "baseline" else base
    intact = read(runs / logit_base / f"{task}.test.jsonl")
    arms = [intact] + [read(p) for p in paths(runs, prefix, MASKS[mask][0], size or MASKS[mask][1], task)]
    for arm in arms:
        if arm.keys() != reference.keys():
            raise ValueError(f"{task} {mask}: incomplete pairing")
        for i in ids:
            if (arm[i]["label"] != reference[i]["label"] or arm[i]["order"] != reference[i]["order"]
                    or sorted(arm[i]["option_logits"]) != LABELS):
                raise ValueError(f"{task} {mask}: label or option mismatch at {i}")

    y = np.array([LABELS.index(reference[i]["label"]) for i in ids])
    actors, groups = np.unique([unit(i) for i in ids], return_inverse=True)
    n = len(actors)
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=N_BOOT)])
    # T8 generated answers were saved without logits. Use its answers and the T10 rerun's logits.
    stats = 100 * np.stack([measure(reference if j == 0 else arm, arm, ids, y, groups, weights)
                            for j, arm in enumerate(arms)])
    if not np.isfinite(stats).all():
        raise ValueError(f"{task} {mask}: bootstrap draw missing a class")
    random = stats[2:].mean(axis=0)
    delta = stats[1] - random
    out = {"n": len(ids), "actors": n, "logit_baseline": logit_base,
           "baseline_prediction_changes": sum(reference[i]["pred"] != intact[i]["pred"] for i in ids)}
    for j, metric in enumerate(["accuracy", "neutral", "invalid", "macro_auc", "softmax_macro_auc", *LABELS]):
        out[metric] = {"intact": stats[0, 0, j], "target": stats[1, 0, j],
                       "target_ci": np.percentile(stats[1, 1:, j], [2.5, 97.5]).tolist(),
                       "random": random[0, j], "seeds": stats[2:, 0, j].tolist(),
                       "delta": delta[0, j], "delta_ci": np.percentile(delta[1:, j], [2.5, 97.5]).tolist()}
    return out


def main(runs, sizes=None, tasks=None):
    masks = sizes or dict.fromkeys(MASKS)
    name = (lambda m, s: m) if sizes is None else (lambda m, s: f"{m}_{s}")
    out = {}
    for av, ap, ab, face, voice, p, b in SETS.values():
        for task, prefix, base in [(face, p, b), (voice, p, b), (av, ap, ab)]:
            if tasks is None or task in tasks:
                out[task] = {name(m, s): compare(runs, task, base, prefix, m, s) for m, s in masks.items()}
    for task in ["face_emotion", "voice_emotion"]:
        if "C" in masks and (tasks is None or f"fresh_{task}" in tasks):
            out[f"fresh_{task}"] = {name("C", masks["C"]): compare(
                runs, task, "t19_test_fresh_baseline", "t19_test_fresh", "C", masks["C"])}
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    extra = sys.argv[2:]
    main(Path(sys.argv[1]), dict(a.split("=") for a in extra if "=" in a) or None,
         [a for a in extra if "=" not in a] or None)
