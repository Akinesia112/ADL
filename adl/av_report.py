"""T21: when the face and the voice come together, does one cover for the other?

On the video+audio emotion task: G of B, C and B+C (target drop minus mean random drop, points) and the
interaction I = G(B+C) - G(B) - G(C) on the same items, with 95% CIs that resample actors. For reference,
the single-modality G of the same masks, and the answer shares under each mask.
    python -m adl.av_report results/runs
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .test_report import N_BOOT, SEEDS, cell, correct, unit

MASKS = {"B": ("B_media_excl", "5"), "C": ("C_media_excl2", "1"), "BC": ("BC_media", "u")}
# name: (av task, mask-run prefix, baseline tag, face task, voice task, single-modality prefix and baseline)
SETS = {"CREMA-D test": ("av_emotion", "t21_test_media", "t21_test_baseline",
                         "face_emotion", "voice_emotion", "t14_test_media", "baseline"),
        "RAVDESS": ("rav_av_emotion", "t20_rav_media", "t20_rav_baseline",
                    "rav_face_emotion", "rav_voice_emotion", "t20_rav_media", "t20_rav_baseline")}


def paths(runs, prefix, X, r, task):
    return [runs / f"{prefix}_{X}_target_{r}" / f"{task}.test.jsonl"] + \
           [runs / f"{prefix}_{X}_random_{r}_s{s}" / f"{task}.test.jsonl" for s in range(SEEDS)]


def answers(path, ids):
    recs = [r for r in map(json.loads, open(path)) if r["id"] in ids]
    n = Counter(r["pred"] for r in recs)
    return "  ".join(f"{k}:{100 * v / len(recs):.0f}%" for k, v in sorted(n.items(), key=lambda kv: -kv[1]))


def interaction(runs, task, prefix, base, rng):
    base_path = runs / base / f"{task}.test.jsonl"
    every = {k: paths(runs, prefix, X, r, task) for k, (X, r) in MASKS.items()}
    if not base_path.exists() or not all(p.exists() for ps in every.values() for p in ps):
        return None
    b = correct(base_path)
    c = {k: [correct(p) for p in ps] for k, ps in every.items()}
    ids = sorted(set(b).intersection(*(set(x) for cs in c.values() for x in cs)))
    t = {k: np.array([cs[0][i] for i in ids]) for k, cs in c.items()}
    rnd = {k: np.array([[x[i] for i in ids] for x in cs[1:]]) for k, cs in c.items()}
    units = np.array([unit(i) for i in ids])
    uniq = np.unique(units)
    index = {u: np.flatnonzero(units == u) for u in uniq}

    def gs(sel):
        g = {k: 100 * (rnd[k][:, sel].mean() - t[k][sel].mean()) for k in MASKS}
        return {**g, "I": g["BC"] - g["B"] - g["C"]}

    est = gs(np.arange(len(ids)))
    boots = [gs(np.concatenate([index[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(N_BOOT)]
    ci = {k: np.percentile([x[k] for x in boots], [2.5, 97.5]) for k in est}
    base_acc = 100 * np.mean([b[i] for i in ids])
    shares = {"intact": answers(base_path, set(ids)), **{k: answers(ps[0], set(ids)) for k, ps in every.items()}}
    return {"n": len(ids), "units": len(uniq), "base_acc": base_acc, "est": est, "ci": ci, "shares": shares}


def main(runs):
    runs = Path(runs)
    for name, (av, prefix, base, face, voice, single_prefix, single_base) in SETS.items():
        print(f"== {name}: {av}")
        res = interaction(runs, av, prefix, base, np.random.default_rng(0))
        if res is None:
            print("  runs missing")
            continue
        acc = {t: 100 * np.mean(list(correct(runs / b / f"{t}.test.jsonl").values()))
               for t, b in ((face, single_base), (voice, single_base)) if (runs / b / f"{t}.test.jsonl").exists()}
        print(f"  intact accuracy: {av} {res['base_acc']:.1f}%  "
              + "  ".join(f"{t} {a:.1f}%" for t, a in acc.items()) + f"   (n={res['n']}, {res['units']} actors)")
        for k in ("B", "C", "BC", "I"):
            lo, hi = res["ci"][k]
            label = "I = G(B+C) - G(B) - G(C)" if k == "I" else f"G_av({k})"
            print(f"  {label:26s} {res['est'][k]:+6.1f} [{lo:+6.1f}, {hi:+6.1f}]")
        rng = np.random.default_rng(0)
        for k, task in (("B", face), ("B", voice), ("C", voice), ("C", face)):
            X, r = MASKS[k]
            s = cell(runs, X, r, task, rng, prefix=single_prefix, base=single_base)
            if s:
                print(f"  single modality: G({k}) on {task:18s} {s['G']:+6.1f} [{s['G_ci'][0]:+6.1f}, {s['G_ci'][1]:+6.1f}]")
        print("  answers:")
        for k, v in res["shares"].items():
            print(f"    {k:6s} {v}")


if __name__ == "__main__":
    main(*sys.argv[1:])
