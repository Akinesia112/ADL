"""Offline (CPU) analysis of the Face-1% lesion from saved option scores, next to Face-5% and Voice-1%.

Writes paper/analysis/: b1_auc.json, b1_bias.json, per_emotion.csv, confusion.csv. See analysis/README.md.
Runs from the repository root or from paper/:
    python3 paper/scripts/make_a_offline_b1.py
Named make_a_* so that `make gen` (sorted order) runs it before the figure and value scripts that read it.

Sign everywhere: delta = target - mean of the 3 layer-matched random masks; negative = the lesion is worse.
Intervals: 2,000 bootstrap draws over CREMA-D test actors (22), 2.5/97.5 percentiles.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from adl import emotion_auc, nonneutral  # noqa: E402
from adl.av_report import MASKS, paths  # noqa: E402
from adl.emotion_auc import LABELS, read  # noqa: E402
from adl.logit_report import scores  # noqa: E402
from adl.test_report import N_BOOT, unit  # noqa: E402

RUNS = REPO / "results" / "runs"
OUT = REPO / "paper" / "analysis"
PREFIX = "t14_test_media"
# key -> (mask name in av_report.MASKS, size %, own task)
LESIONS = {"b1": ("B", "1", "face_emotion"), "b5": ("B", "5", "face_emotion"), "c1": ("C", "1", "voice_emotion")}
TASKS = ("face_emotion", "voice_emotion")
NEU = LABELS.index("NEU")
FIVE = [j for j in range(len(LABELS)) if j != NEU]
ANSWERS = LABELS + ["invalid"]


def rel(p):
    return str(Path(p).relative_to(REPO))


def arms(lesion, task):
    """Paired runs as dicts: generated-answer baseline, logit baseline, target, random seeds 0-2."""
    mask, size, _ = LESIONS[lesion]
    files = paths(RUNS, PREFIX, MASKS[mask][0], size, task)
    base, logit_base = read(RUNS / "baseline" / f"{task}.test.jsonl"), read(RUNS / "logit_test_baseline" / f"{task}.test.jsonl")
    lesioned = [read(f) for f in files]
    ids = sorted(base)
    for a in [logit_base, *lesioned]:
        assert a.keys() == base.keys(), f"{lesion} {task}: incomplete pairing"
        assert all(a[i]["label"] == base[i]["label"] and a[i]["order"] == base[i]["order"] for i in ids)
    return ids, base, logit_base, lesioned, [rel(RUNS / "logit_test_baseline")] + [rel(f.parent) for f in files]


def actor_weights(ids, seed, with_point=True):
    actors, groups = np.unique([unit(i) for i in ids], return_inverse=True)
    n = len(actors)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=N_BOOT)
    return actors, groups, (np.vstack([np.ones(n), w]) if with_point else w)


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


# ---- A. AUROC (adl.emotion_auc, size given explicitly) -------------------------------------------
def auc_part():
    out = {}
    for lesion, (mask, size, own) in LESIONS.items():
        out[lesion] = {}
        for task in TASKS:
            r = emotion_auc.compare(RUNS, task, "baseline", PREFIX, mask, size)
            out[lesion][task] = dict(own=task == own, mask=MASKS[mask][0], size=size, **r)
    # Face-5% and Voice-1% must reproduce the published T22 numbers exactly.
    t22 = json.loads((REPO / "doc/codex/t22_auc.json").read_text())
    for lesion, mask in (("b5", "B"), ("c1", "C")):
        for task in TASKS:
            mine = {k: v for k, v in out[lesion][task].items() if k not in ("own", "mask", "size")}
            assert json.loads(json.dumps(mine)) == t22[task][mask], f"{lesion} {task} differs from t22_auc.json"
    return out


# ---- D. five-way without neutral (adl.nonneutral) plus five-way forced-choice accuracy -------------
def five_part():
    five_pub = json.loads((REPO / "doc/codex/five.json").read_text())
    out = {}
    for lesion, (mask, size, own) in LESIONS.items():
        out[lesion] = {}
        for task in TASKS:
            auc = nonneutral.compare(nonneutral.old(RUNS, task, mask, size))
            if lesion in ("b5", "c1"):
                assert json.loads(json.dumps(auc)) == five_pub[task][mask], f"{lesion} {task} differs from five.json"
            ids, _, logit_base, lesioned, _ = arms(lesion, task)
            keep = [i for i in ids if logit_base[i]["label"] != "NEU"]
            y = np.array([LABELS.index(logit_base[i]["label"]) for i in keep])
            order = np.array([[LABELS.index(k) for k in logit_base[i]["order"] if k != "NEU"] for i in keep])
            hits = []
            for a in [logit_base, *lesioned]:
                lg = scores(a, keep, LABELS)
                choice = np.take_along_axis(lg, order, axis=1).argmax(1)
                hits.append(order[np.arange(len(keep)), choice] == y)
            hits = np.array(hits, float)
            _, groups, w = actor_weights(keep, 0)
            iw = w[:, groups]
            acc = (iw @ hits.T) / iw.sum(1, keepdims=True)  # [draw, arm]
            d = acc[:, 1] - acc[:, 2:].mean(1)
            out[lesion][task] = dict(
                own=task == own, auroc=auc,
                forced_choice_accuracy=dict(n=len(keep), intact=acc[0, 0], target=acc[0, 1],
                                            random=acc[0, 2:].mean(), seeds=acc[0, 2:].tolist(),
                                            delta=d[0], delta_ci=ci(d[1:])))
    return out


# ---- B. neutral bias: cross-fitted per-option offsets within the CREMA-D test actors --------------
def constrained(matrix, order):
    """First-step choice among the six shown options (ties go to the earlier option, as adl.neutral_bias)."""
    choice = np.take_along_axis(matrix, order, axis=1).argmax(1)
    return order[np.arange(len(order)), choice]


def corrected(raw, groups, folds):
    """Subtract per-option mean logits estimated on the other folds' actors. folds: actor index -> fold.
    A single fold means in-sample: offsets from all items (no labels are used either way)."""
    item_fold = folds[groups]
    if len(np.unique(folds)) == 1:
        return raw - raw.mean(0)
    adj = np.empty_like(raw)
    for f in np.unique(folds):
        inside = item_fold == f
        adj[inside] = raw[inside] - raw[~inside].mean(0)
    return adj


def bias_one(lesion, task, folds_for):
    ids, _, logit_base, lesioned, sources = arms(lesion, task)
    actors, groups, w = actor_weights(ids, 22, with_point=False)
    order = np.array([[LABELS.index(k) for k in logit_base[i]["order"]] for i in ids])
    y = np.array([LABELS.index(logit_base[i]["label"]) for i in ids])
    folds = folds_for(len(actors))
    per = []  # per arm: [item, 4] = raw hit, raw neutral, adjusted hit, adjusted neutral
    gen = []
    for a in [logit_base, *lesioned]:
        raw = scores(a, ids, LABELS)
        cols = []
        for m in (raw, corrected(raw, groups, folds)):
            p = constrained(m, order)
            cols += [p == y, p == NEU]
        per.append(np.column_stack(cols).astype(float))
        gen.append(np.mean([a[i]["pred"] == a[i]["label"] for i in ids]))
    per = np.array(per)
    iw = w[:, groups]

    def boot(v):
        return (iw @ v) / iw.sum(1)

    res = {"n": len(ids), "actors": len(actors), "runs": sources}
    for name, v in (("intact", per[0]), ("target", per[1]), ("random", per[2:].mean(0))):
        acc, neutral, adj, adj_neutral = v.mean(0)
        res[name] = dict(acc=acc, neutral=neutral, adjusted=adj, adjusted_neutral=adj_neutral,
                         gain=adj - acc, gain_ci=ci(boot(v[:, 2] - v[:, 0])))
    res["random"]["seeds_adjusted"] = per[2:, :, 2].mean(1).tolist()
    res["generated_acc"] = dict(intact_logit_run=gen[0], target=gen[1], random=float(np.mean(gen[2:])))
    for col, key in ((0, "gap_raw"), (2, "gap_adjusted"), (1, "gap_neutral_raw"), (3, "gap_neutral_adjusted")):
        d = per[1, :, col] - per[2:, :, col].mean(0)
        res[key] = d.mean()
        res[key + "_ci"] = ci(boot(d))
    return res


def bias_part():
    def halves(n):  # actors sorted by ID, alternately assigned
        return np.arange(n) % 2

    def loao(n):
        return np.arange(n)

    def insample(n):  # one fold: offsets fitted on all actors, labels unused
        return np.zeros(n, int)

    out = {}
    for lesion, (_, _, own) in LESIONS.items():
        out[lesion] = {}
        for task in TASKS:
            r = bias_one(lesion, task, halves)
            r["own"] = task == own
            r["sensitivity"] = {}
            for name, rule in (("leave_one_actor_out", loao), ("in_sample", insample)):
                s = bias_one(lesion, task, rule)
                r["sensitivity"][name] = dict(target_adjusted=s["target"]["adjusted"],
                                              random_adjusted=s["random"]["adjusted"],
                                              gap_adjusted=s["gap_adjusted"], gap_adjusted_ci=s["gap_adjusted_ci"])
            gaps = []
            rng = np.random.default_rng(7)
            for _ in range(200):
                gaps.append(bias_one_gap(lesion, task, rng))
            r["sensitivity"]["random_halves_200"] = dict(gap_adjusted_min=min(gaps), gap_adjusted_median=float(np.median(gaps)),
                                                         gap_adjusted_max=max(gaps))
            out[lesion][task] = r
    return out


_cache = {}


def bias_one_gap(lesion, task, rng):
    """Point estimate of the adjusted gap for one random 11/11 actor split."""
    if (lesion, task) not in _cache:
        ids, _, logit_base, lesioned, _ = arms(lesion, task)
        _, groups = np.unique([unit(i) for i in ids], return_inverse=True)
        order = np.array([[LABELS.index(k) for k in logit_base[i]["order"]] for i in ids])
        y = np.array([LABELS.index(logit_base[i]["label"]) for i in ids])
        raws = [scores(a, ids, LABELS) for a in [logit_base, *lesioned]]
        _cache[lesion, task] = groups, order, y, raws
    groups, order, y, raws = _cache[lesion, task]
    n = groups.max() + 1
    folds = np.zeros(n, int)
    folds[rng.permutation(n)[: n // 2]] = 1
    hit = [np.mean(constrained(corrected(r, groups, folds), order) == y) for r in raws]
    return float(hit[1] - np.mean(hit[2:]))


# ---- C. per-emotion recall and confusion (generated answers) -------------------------------------
def answer_index(pred):
    return LABELS.index(pred) if pred in LABELS else len(LABELS)


def per_emotion_part():
    rows, conf = [], []
    for lesion, (mask, size, own) in LESIONS.items():
        for task in TASKS:
            ids, base, _, lesioned, sources = arms(lesion, task)
            _, groups, w = actor_weights(ids, 0)
            y = np.array([LABELS.index(base[i]["label"]) for i in ids])
            # Intact = the generated-answer baseline, as in cells.csv.
            preds = np.array([[answer_index(a[i]["pred"]) for i in ids] for a in [base, *lesioned]])
            hit = (preds == y).astype(float)
            iw = w[:, groups]
            common = dict(lesion=lesion, mask=MASKS[mask][0], size_pct=size, task=task, own_task=int(task == own))
            for j, emo in enumerate(LABELS):
                sel = y == j
                den = iw[:, sel].sum(1)
                rec = np.stack([(iw[:, sel] @ h[sel]) / den for h in hit])  # [arm, draw]
                rnd = rec[2:].mean(0)
                d = rec[1] - rnd
                di = rec[1] - rec[0]
                n = int(sel.sum())
                for cond, v, lo_hi in (("intact", rec[0], None), ("target", rec[1], ci(rec[1, 1:])),
                                       ("random_mean", rnd, ci(rnd[1:])),
                                       *((f"random_s{s}", rec[2 + s], None) for s in range(3)),
                                       ("delta", d, ci(d[1:])), ("target_minus_intact", di, ci(di[1:]))):
                    rows.append(dict(common, emotion=emo, condition=cond, recall_pct=100 * v[0], n_items=n,
                                     ci_lo=None if lo_hi is None else 100 * lo_hi[0],
                                     ci_hi=None if lo_hi is None else 100 * lo_hi[1],
                                     source=";".join([rel(RUNS / "baseline")] + sources[1:])))
            for cond, arm_idx in (("intact", [0]), ("target", [1]), ("random_mean", [2, 3, 4])):
                for j, emo in enumerate(LABELS):
                    sel = y == j
                    for k, ans in enumerate(ANSWERS):
                        count = np.mean([(preds[a][sel] == k).sum() for a in arm_idx])
                        conf.append(dict(common, condition=cond, true=emo, answered=ans, count=count,
                                         pct_of_true=100 * count / sel.sum(), n_true=int(sel.sum())))
    return rows, conf


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else ("" if v is None else v)) for k, v in r.items()})


def main():
    OUT.mkdir(exist_ok=True)
    meta = {"units": "AUROC and rates x100 (points) in 'auroc'; 0-1 in 'five_way'", "sign": "delta = target - mean random",
            "bootstrap": f"{N_BOOT} draws over CREMA-D test actors"}
    auc = {"_meta": meta, "auroc": auc_part(), "five_way": five_part()}
    (OUT / "b1_auc.json").write_text(json.dumps(clean(auc), indent=2, allow_nan=False) + "\n")
    bias = {"_meta": {"units": "0-1", "sign": "gap = target - mean random; gain = adjusted - raw",
                      "procedure": "cross-fitted per-option mean-logit offsets within CREMA-D test actors "
                                   "(two halves by sorted actor ID, alternating); not the published RAVDESS transfer"},
            **bias_part()}
    (OUT / "b1_bias.json").write_text(json.dumps(clean(bias), indent=2, allow_nan=False) + "\n")
    rows, conf = per_emotion_part()
    write_csv(OUT / "per_emotion.csv", rows)
    write_csv(OUT / "confusion.csv", conf)
    print(f"wrote {rel(OUT)}/b1_auc.json b1_bias.json per_emotion.csv ({len(rows)} rows) confusion.csv ({len(conf)} rows)")


if __name__ == "__main__":
    main()
