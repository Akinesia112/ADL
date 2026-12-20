"""T27b: the exclusion threshold (--exclude-top) of B_media_excl and C_media_excl2 at 5%, 10% and 20%.
    python -m adl.t27b_report results/runs
The 10% masks are the committed B_media_excl / C_media_excl2 and their t14_test_media runs (T16, T18);
the 5% and 20% masks are <family>_top5 / _top20 with t27_test_media runs, on the same test items.
1. Reproduction: this machine's rerun of the 10% target masks (t27_repro_*) against the committed runs.
2. Mask facts: excluded neurons, Jaccard with the 10% mask, split-half Jaccard, first-order estimates.
3. G on test, the three thresholds side by side (actor / image bootstrap, a fresh generator per cell,
   so a 10% interval can differ by a few tenths from the T16 / T18 reports, which share one stream).
4. Pre-registered verdicts: the T8 rule per family, size and threshold.
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import logit_report
from .t11_report import jaccard, passed, t8_verdict, within
from .test_report import TASKS, cell

# family -> (own task, sizes)
FAMILIES = {"B_media_excl": ("face_emotion", ["5"]), "C_media_excl2": ("voice_emotion", ["1", "5"])}
THRESHOLDS = ["5", "10", "20"]
# Where each family's 10% runs come from (T27b reproduction rule): B's check passed, so the committed
# t14_test_media runs; C's voice_age fell below 98% agreement, so its reruns on the T27b machine.
TEN = {"B_media_excl": "t14_test_media", "C_media_excl2": "t27_repro"}
REPRO = {"B_media_excl": "5", "C_media_excl2": "1"}
FIRST_ORDER = ["face_emotion", "voice_emotion", "voice_sex", "voice_age", "voice_age_answers"]


def mask_dir(family, x):
    return family if x == "10" else f"{family}_top{x}"


def prefix(family, x):
    return TEN[family] if x == "10" else "t27_test_media"


def preds(path):
    return {r["id"]: r["pred"] for r in map(json.loads, open(path))}


def reproduction(runs):
    print("== 1. reproduction: rerun of the 10% target masks vs the committed runs (same item, same answer)")
    for family, r in REPRO.items():
        for task in TASKS:
            new = runs / f"t27_repro_{family}_target_{r}" / f"{task}.test.jsonl"
            old = runs / f"t14_test_media_{family}_target_{r}" / f"{task}.test.jsonl"
            if not (new.exists() and old.exists()):
                print(f"  {family} {r}% {task:14s} not run")
                continue
            a, b = preds(new), preds(old)
            ids = sorted(set(a) & set(b))
            same = np.mean([a[i] == b[i] for i in ids])
            print(f"  {family} {r}% {task:14s} n={len(ids):3d} same answer {same:.3f}; accuracy "
                  f"new {acc(new, ids):.3f} committed {acc(old, ids):.3f}")


def acc(path, ids):
    keep = set(ids)
    recs = [r for r in map(json.loads, open(path)) if r["id"] in keep]
    return float(np.mean([r["pred"] == r["label"] for r in recs]))


def media_scores(runs):
    """Mean attribution at the media tokens per neuron, for the tasks in FIRST_ORDER whose attr.npy is here."""
    out = {}
    for task in FIRST_ORDER:
        path = runs / "t11" / "attr" / f"{task}.loc"
        if (path / "attr.npy").exists():
            from .select import attr_scores  # loads adl.omni, so only when the attributions are present
            out[task] = attr_scores(path, "media")[0]
    return out


def first_order(score, mask):
    v = score[mask]
    return v[v > 0].sum(), v[v < 0].sum(), v.sum()


def mask_facts(runs):
    print("\n== 2. mask facts")
    masks = runs / "masks"
    scores = media_scores(runs)
    for family, (_, sizes) in FAMILIES.items():
        for x in THRESHOLDS:
            d = masks / mask_dir(family, x)
            if not (d / "masks.json").exists():
                print(f"  {d.name}: not built")
                continue
            info = json.loads((d / "masks.json").read_text())
            excluded = int(np.isneginf(np.load(d / "score.npy")).sum()) if (d / "score.npy").exists() else None
            print(f"  {d.name}: exclude_top {info.get('exclude_top')}; excluded neurons {excluded}"
                  + (f" ({excluded / 530432:.1%} of all)" if excluded is not None else ""))
            for r in sizes:
                t = np.load(d / f"target_{r}.npy")
                ref = np.load(masks / family / f"target_{r}.npy")
                f = info["fracs"][r]
                print(f"    {r}%: n {int(t.sum())}; J with the 10% mask {jaccard(t, ref):.3f}; split-half J "
                      f"{f['split_half_jaccard']:.3f} (random {f['random_jaccard']:.3f}); layers {f['per_layer']}")
                rs = [np.load(d / f"random_{r}_s{s}.npy") for s in range(3)]
                for task, s in scores.items():
                    p, n, tot = first_order(s, t)
                    rnd = np.mean([s[m].sum() for m in rs])
                    print(f"      first-order {task:18s} +{p:.3f} / {n:.3f} / {tot:+.3f} (random {rnd:+.3f})")


def fmt(v):
    return f"{'not run':>24s}" if v is None else f"{v['G']:+7.1f} [{v['G_ci'][0]:+5.1f}, {v['G_ci'][1]:+5.1f}]"


def g_tables(runs):
    print("\n== 3. G on test: target drop - mean random drop, points [actor / image CI]")
    res = {}
    for family, (own, sizes) in FAMILIES.items():
        for r in sizes:
            print(f"  -- {family} {r}% (own task {own})")
            extra = TEN[family] != "t14_test_media"  # also show the committed 10% runs
            print(f"  {'task':15s}" + "".join(f"{'top ' + x + '%':>24s}" for x in THRESHOLDS)
                  + (f"{'10% committed':>24s}" if extra else ""))
            for task in TASKS:
                line = f"  {task:15s}"
                for x in THRESHOLDS:
                    v = cell(runs, mask_dir(family, x), r, task, np.random.default_rng(0), prefix(family, x))
                    res[mask_dir(family, x), r, task] = v
                    line += fmt(v)
                if extra:
                    line += fmt(cell(runs, family, r, task, np.random.default_rng(0), "t14_test_media"))
                print(line)
            for x in THRESHOLDS:  # voice_age refusals (T17, T18): invalid answers under target vs random
                runs_x = [runs / f"{prefix(family, x)}_{mask_dir(family, x)}_{s}" / "voice_age.test.summary.json"
                          for s in [f"target_{r}"] + [f"random_{r}_s{k}" for k in range(3)]]
                if all(p.exists() for p in runs_x):
                    inv = [json.loads(p.read_text())["invalid_rate"] for p in runs_x]
                    print(f"  voice_age invalid rate, top {x}%: target {inv[0]:.3f}, random "
                          + " / ".join(f"{v:.3f}" for v in inv[1:]))
    return res


def auroc(runs):
    print("\n== 3b. G_AUROC (descriptive) on the own task and voice_age")
    for family, (own, sizes) in FAMILIES.items():
        for r in sizes:
            for x in THRESHOLDS:
                for task in dict.fromkeys([own, "voice_age"]):
                    pre, d = prefix(family, x), mask_dir(family, x)
                    target = runs / f"{pre}_{d}_target_{r}" / f"{task}.test.jsonl"
                    if not target.exists() or not (runs / "logit_test_baseline" / f"{task}.test.jsonl").exists():
                        continue
                    print(f"  -- {d} {r}% {task}")
                    logit_report.main(runs, task, "test", "logit_test_baseline", f"{pre}_{d}_target_{r}",
                                      f"{pre}_{d}_random_{r}_s*")


def verdicts(res):
    print("\n== 4. pre-registered verdicts (T8 rule; docs/test-plan.md T27b)")
    for family, (own, sizes) in FAMILIES.items():
        for r in sizes:
            ok = {}
            for x in THRESHOLDS:
                d = mask_dir(family, x)
                if all(res.get((d, r, t)) is None for t in TASKS):
                    continue
                t8_verdict(res, d, r, own, TASKS)
                ok[x] = (passed(res, d, r, own) and all(within(res, d, r, t) for t in TASKS if t != own)
                         and all(res.get((d, r, t)) for t in TASKS))
            print(f"  {family} {r}%: passes at thresholds {[x for x, v in ok.items() if v]} of {list(ok)}")


def main(runs="results/runs"):
    runs = Path(runs)
    reproduction(runs)
    mask_facts(runs)
    res = g_tables(runs)
    auroc(runs)
    verdicts(res)


if __name__ == "__main__":
    main(*sys.argv[1:])
