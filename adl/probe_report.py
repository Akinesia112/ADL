"""Paired, group-resampled T23 and T24 results. Rates and AUROCs use 0 to 1 units."""
import json
import sys
from pathlib import Path

import numpy as np

from .emotion_auc import auc_draws
from .test_report import N_BOOT

EXPECTED = dict(meld=300, cped=600, trec=500, face_emotion=300, voice_emotion=300, voice_sentence=150,
                face_sex=150, voice_sex=150, face_age=150, voice_age=150, scene=120, object=90)


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == EXPECTED[path.stem]
    labels = sorted(rows[0]["order"])
    arms = list(rows[0]["logits"])
    for r in rows:
        assert sorted(r["order"]) == labels and r["label"] in labels
        assert set(r["first"]) == set(r["logits"]) == set(arms)
        lo, hi = r["span"]
        assert 0 < lo < hi < r["length"]
    groups, g = np.unique([r["group"] for r in rows], return_inverse=True)
    y = np.array([labels.index(r["label"]) for r in rows])
    classes = np.bincount(y, minlength=len(labels))
    assert classes.min() > 0
    n = len(groups)
    rng = np.random.default_rng(22)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=N_BOOT)])
    w = weights[:, g]
    w /= w.sum(axis=1, keepdims=True)
    pred = {}
    metrics = ["acc", "invalid", "auc"]
    if "NEU" in labels:
        metrics += ["neutral", *labels]
    for arm in arms:
        raw = np.array([r["logits"][arm] for r in rows])
        assert np.isfinite(raw).all()
        choice = raw.argmax(axis=1)
        assert all(r["first"][arm] in (None, r["order"][i]) for r, i in zip(rows, choice))
        order = np.array([[labels.index(v) for v in r["order"]] for r in rows])
        answer = order[np.arange(len(rows)), choice]
        lg = np.take_along_axis(raw, order.argsort(axis=1), axis=1)
        auc = auc_draws(y, len(labels) * lg - lg.sum(axis=1, keepdims=True), g, weights)
        invalid = np.array([r["first"][arm] is None for r in rows])
        stats = [w @ (answer == y), w @ invalid, auc.mean(1)]
        if "NEU" in labels:
            stats += [w @ (answer == labels.index("NEU")), *auc.T]
        pred[arm] = np.column_stack(stats)
    out = {"groups": n, "n": len(rows), "labels": dict(zip(labels, classes.tolist())),
           "intact": dict(zip(metrics, pred["intact"][0])), "masks": {}}
    for name in arms:
        if name == "intact" or "_s" in name:
            continue
        controls = np.stack([pred[f"{name}_s{s}"] for s in range(3)])
        delta = pred[name] - controls.mean(0)
        valid = np.isfinite(delta[1:, 2])
        lo, hi = np.nanpercentile(delta[1:], [2.5, 97.5], axis=0)
        out["masks"][name] = {"auc_draws": int(valid.sum()), **{
            key: dict(target=pred[name][0, j], random=controls[:, 0, j].tolist(),
                      delta=delta[0, j], ci=[lo[j], hi[j]]) for j, key in enumerate(metrics)}}
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    tasks = sys.argv[2:] or EXPECTED
    results = {name: summarize(root / f"{name}.jsonl") for name in tasks}
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))
