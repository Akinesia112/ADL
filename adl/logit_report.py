"""Bias-robust effect of a mask: macro one-vs-rest AUROC from the option logits.

Accuracy can stay flat when a mask only moves the answer bias (for example away from "neutral"):
recall falls in one class and rises in others. AUROC on s_k = logit_k - mean(other logits) does not
change when a constant is added to one class's logit, so it measures whether the model
still ranks the right emotion higher, apart from bias. Also reports mean log p(correct).
    python -m adl.logit_report results/runs face_emotion test logit_test_B_target_5 logit_test_B_random_5_s0 ...
The first run name after the split is the baseline. A run name may end in a "*" glob for its seeds,
such as logit_test_B_random_5_s*, and is then averaged over seeds before taking G.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def load(runs, run, task, split):
    path = Path(runs) / run / f"{task}.{split}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(path)) if "option_logits" in r}


def scores(recs, ids, labels):
    """(n_items, n_labels) raw option logits, in `labels` order."""
    return np.array([[recs[rid]["option_logits"][k] for k in labels] for rid in ids])


def auroc(pos, neg):
    """Mann-Whitney AUROC with average ranks for ties."""
    r = rankdata(np.concatenate([pos, neg]))
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(lg, y, labels):
    """Macro one-vs-rest AUROC on s_k = l_k - mean(l_-k), and mean log p(correct).

    s_k shifts by the same amount for every item when any one class gets a constant bias,
    so the AUROC ignores answer bias. log p(correct) does not, and is reported beside it.
    """
    n = lg.shape[1]
    s = (lg * n - lg.sum(1, keepdims=True)) / (n - 1)
    aucs = [auroc(s[y == j, j], s[y != j, j]) for j in range(n) if (y == j).any() and (y != j).any()]
    m = lg.max(1, keepdims=True)
    logp = lg - (m + np.log(np.exp(lg - m).sum(1, keepdims=True)))
    return float(np.mean(aucs)), float(logp[np.arange(len(y)), y].mean())


def unit_of(rid):
    name = rid.split("/")[-1]
    return name.split("_")[0] if rid.startswith("cremad/") else rid


def main(runs, task, split, base, *others, n_boot=2000):
    groups = {}
    for o in others:
        if o.endswith("*"):
            groups[o] = sorted(p.name for p in Path(runs).glob(o) if (p / f"{task}.{split}.jsonl").exists())
        else:
            groups[o] = [o]
    recs = {r: load(runs, r, task, split) for r in [base] + [x for g in groups.values() for x in g]}
    ids = sorted(set.intersection(*[set(v) for v in recs.values()]))
    labels = sorted(next(iter(recs[base].values()))["option_logits"])
    y = np.array([labels.index(recs[base][i]["label"]) for i in ids])
    S = {r: scores(v, ids, labels) for r, v in recs.items()}
    units = np.array([unit_of(i) for i in ids])
    uniq = sorted(set(units))
    idx = {u: np.where(units == u)[0] for u in uniq}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(n_boot)]

    def drop(r, sel):
        a0, l0 = metrics(S[base][sel], y[sel], labels)
        a1, l1 = metrics(S[r][sel], y[sel], labels)
        return 100 * (a0 - a1), l0 - l1

    full = np.arange(len(ids))
    print(f"{task}.{split}: {len(ids)} items, {len(uniq)} units, labels {labels}")
    a0, l0 = metrics(S[base], y, labels)
    print(f"  {base}: macro AUROC {a0:.4f}  mean log p(correct) {l0:.3f}")
    res = {}
    for g, members in groups.items():
        d = np.mean([drop(r, full) for r in members], axis=0)
        bs = np.array([np.mean([drop(r, b) for r in members], axis=0) for b in boots])
        res[g] = (d, bs)
        lo, hi = np.percentile(bs[:, 0], [2.5, 97.5])
        print(f"  {g} (n={len(members)}): AUROC drop {d[0]:+.2f} pts [{lo:+.2f}, {hi:+.2f}]  logp drop {d[1]:+.3f}")
    keys = list(groups)
    targets = [g for g in keys if "random" not in g]
    randoms = [g for g in keys if "random" in g]
    for tg in targets:
        for rg in randoms:
            gd = res[tg][1][:, 0] - res[rg][1][:, 0]
            G = res[tg][0][0] - res[rg][0][0]
            lo, hi = np.percentile(gd, [2.5, 97.5])
            print(f"  G_AUROC {tg} - {rg}: {G:+.2f} pts [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
