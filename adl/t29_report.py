"""T29: on the video+audio emotion task, B zeroed on the video tokens only versus on both media spans.

G_v: B_media_excl 1% zeroed on the video span only (t29_*), against its 3 random masks zeroed the same way.
G_m: the same masks zeroed on the video and the audio span, as in T21 (t21_test_media, t20_rav_media).
Delta = G_m - G_v, the part of the drop that needs B on the audio span. Points, positive = drop, as in
adl.av_report. 95% CIs: 2,000 draws over actors; G_v, G_m and Delta come from the same draws.
The verdict applies the rules in docs/test-plan.md "T29" to CREMA-D; RAVDESS is described only.
    python -m adl.t29_report results/runs > results/runs/t29_report.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

from .av_report import paths
from .test_report import LIMIT, N_BOOT, correct, unit

X, R = "B_media_excl", "1"
# name: (task, intact run, both-spans prefix, video-only prefix)
SETS = {"CREMA-D test": ("av_emotion", "t21_test_baseline", "t21_test_media", "t29_test_video"),
        "RAVDESS": ("rav_av_emotion", "t20_rav_baseline", "t20_rav_media", "t29_rav_video")}


def neutral(path, ids):
    preds = [r["pred"] for r in map(json.loads, open(path)) if r["id"] in ids]
    return 100 * preds.count("NEU") / len(preds)


def compare(runs, task, base, both, video, rng):
    base_path = runs / base / f"{task}.test.jsonl"
    arms = {"m": paths(runs, both, X, R, task), "v": paths(runs, video, X, R, task)}
    if not base_path.exists() or not all(p.exists() for ps in arms.values() for p in ps):
        return None
    got = {k: [correct(p) for p in ps] for k, ps in arms.items()}
    b = correct(base_path)
    ids = sorted(set(b).intersection(*(set(x) for xs in got.values() for x in xs)))
    t = {k: np.array([xs[0][i] for i in ids]) for k, xs in got.items()}
    rnd = {k: np.array([[x[i] for i in ids] for x in xs[1:]]) for k, xs in got.items()}
    units = np.array([unit(i) for i in ids])
    uniq = np.unique(units)
    index = {u: np.flatnonzero(units == u) for u in uniq}

    def gs(sel):
        g = {k: 100 * (rnd[k][:, sel].mean() - t[k][sel].mean()) for k in arms}
        return {"G_m": g["m"], "G_v": g["v"], "D": g["m"] - g["v"]}

    est = gs(np.arange(len(ids)))
    boots = [gs(np.concatenate([index[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(N_BOOT)]
    ci = {k: np.percentile([x[k] for x in boots], [2.5, 97.5]) for k in est}
    keep = set(ids)
    acc = {"intact": 100 * np.mean([b[i] for i in ids]),
           **{f"target_{k}": 100 * t[k].mean() for k in arms}, **{f"random_{k}": 100 * rnd[k].mean() for k in arms}}
    neu = {"intact": neutral(base_path, keep),
           **{f"target_{k}": neutral(ps[0], keep) for k, ps in arms.items()},
           **{f"random_{k}": np.mean([neutral(p, keep) for p in ps[1:]]) for k, ps in arms.items()}}
    return {"n": len(ids), "units": len(uniq), "est": est, "ci": ci, "acc": acc, "neu": neu}


def verdict(est, ci):
    """The T29 rules (docs/test-plan.md), in the order written there."""
    gv, gm, d = est["G_v"], est["G_m"], est["D"]
    v_hurts = gv >= LIMIT and ci["G_v"][0] > 0
    m_hurts = gm >= LIMIT and ci["G_m"][0] > 0
    d_zero = ci["D"][0] <= 0 <= ci["D"][1]
    d_pos = d > 0 and ci["D"][0] > 0
    if v_hurts and d_zero:
        return "1 壓過成立：只壞看臉就足以讓影音題掉分，聲音沒有補上。"
    if d_pos and v_hurts:
        return f"2 壓過存在，但 T21 的掉分有一部分（Δ / G_m = {100 * d / gm:.0f}%）是 B 碰到聲音造成的。"
    if not v_hurts and m_hurts:
        share = f"，Δ / G_m = {100 * d / gm:.0f}%" if d_pos else ""
        return f"3 主要來自碰到聲音：只關影片時沒有達到門檻{share}。T21 的不對稱不能歸因於壞掉的臉。"
    return "4 不符合 1 到 3，照實描述。"


def main(runs):
    runs = Path(runs)
    for name, (task, base, both, video) in SETS.items():
        print(f"== {name}: {task}, {X} {R}%")
        res = compare(runs, task, base, both, video, np.random.default_rng(0))
        if res is None:
            print("  runs missing")
            continue
        a, n = res["acc"], res["neu"]
        print(f"  n={res['n']}, {res['units']} actors. Accuracy (answers NEU):")
        print(f"    intact                       {a['intact']:5.1f}%  ({n['intact']:.0f}%)")
        for k, label in (("m", "video + audio spans"), ("v", "video span only")):
            print(f"    B {label:26s} {a[f'target_{k}']:5.1f}%  ({n[f'target_{k}']:.0f}%)"
                  f"   3 random: {a[f'random_{k}']:5.1f}%  ({n[f'random_{k}']:.0f}%)")
        for k, label in (("G_m", "G_m (video + audio spans)"), ("G_v", "G_v (video span only)"),
                         ("D", "Delta = G_m - G_v")):
            lo, hi = res["ci"][k]
            print(f"  {label:28s} {res['est'][k]:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")
        if name.startswith("CREMA-D"):
            print("  verdict: " + verdict(res["est"], res["ci"]))
        else:
            print("  (replication, described only)")


if __name__ == "__main__":
    main(*sys.argv[1:])
