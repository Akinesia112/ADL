"""T8 + T9: test-split drop matrix with cluster-bootstrap CIs, pre-registered verdicts, mask overlap.

    python -m adl.test_report results/runs

Uses runs/sweep_choice.json for each ability's mask size, runs/baseline/<task>.test.jsonl,
runs/test_<X>_target_<r>/ and runs/test_<X>_random_<r>_s{0,1,2}/.
drop = 100 * (baseline - masked) accuracy on shared items; G = target drop - mean random drop.
Resampling unit: actor for CREMA-D items, image for Places / Caltech items. G_ci (pre-registered,
used for the verdicts) resamples units only; G_ci_seed also resamples the 3 random-mask seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

TASKS = ["scene", "object", "face_emotion", "voice_emotion", "face_sex", "voice_sex", "voice_sentence",
         "face_age", "voice_age"]
OWN = {"A": "scene", "B": "face_emotion", "C": "voice_emotion"}
CROSS = {"B": "voice_emotion", "C": "face_emotion"}  # the B<->C research cells, reported apart
SEEDS = 3
LIMIT = 5.0
N_BOOT = 2000


def correct(path):
    return {r["id"]: float(r["pred"] == r["label"]) for r in map(json.loads, open(path))}


def unit(item_id):
    """The bootstrap unit: the actor for CREMA-D and RAVDESS items, the item itself for images."""
    if item_id.startswith("cremad/"):
        return item_id.split("/")[1].split("_")[0]
    if item_id.startswith("ravdess/"):
        return "rav" + item_id.rsplit("-", 1)[1]
    return item_id


def cell(runs, X, r, task, rng, prefix="test", split="test", base="baseline"):
    """Runs runs/<prefix>_<X>_target_<r>/ and runs/<prefix>_<X>_random_<r>_s{0,1,2}/ on `split`."""
    paths = [runs / f"{prefix}_{X}_target_{r}" / f"{task}.{split}.jsonl"] + \
            [runs / f"{prefix}_{X}_random_{r}_s{s}" / f"{task}.{split}.jsonl" for s in range(SEEDS)]
    base_path = runs / base / f"{task}.{split}.jsonl"
    if not base_path.exists() or not all(p.exists() for p in paths):
        return None
    base = correct(base_path)
    runs_c = [correct(p) for p in paths]
    ids = sorted(set(base).intersection(*map(set, runs_c)))
    b = np.array([base[i] for i in ids])
    t = np.array([runs_c[0][i] for i in ids])
    rnd = np.array([[c[i] for i in ids] for c in runs_c[1:]])  # (seed, item)
    units = np.array([unit(i) for i in ids])
    uniq = np.unique(units)
    index = {u: np.flatnonzero(units == u) for u in uniq}

    def stats(sel, seeds=slice(None)):
        dt = 100 * (b[sel] - t[sel]).mean()
        dr = 100 * (b[sel] - rnd[seeds][:, sel].mean(0)).mean()
        return dt, dr, dt - dr

    def draw(g):
        return np.concatenate([index[u] for u in g.choice(uniq, len(uniq))])

    dt, dr, g = stats(np.arange(len(ids)))
    # G_ci: actors only (pre-registered). G_ci_seed: actors and random-mask seeds, both resampled;
    # its own generator keeps G_ci identical to the T8 numbers.
    boots = np.array([stats(draw(rng))[2] for _ in range(N_BOOT)])
    srng = np.random.default_rng(1)
    boots_s = np.array([stats(draw(srng), srng.integers(SEEDS, size=SEEDS))[2] for _ in range(N_BOOT)])
    return {"n": len(ids), "units": len(uniq), "base_acc": float(b.mean()), "drop_target": dt,
            "drop_random": dr, "G": g, "G_ci": np.percentile(boots, [2.5, 97.5]).tolist(),
            "G_ci_seed": np.percentile(boots_s, [2.5, 97.5]).tolist(),
            "G_per_seed": (100 * (rnd.mean(1) - t.mean())).tolist()}


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


def main(runs, *extra):
    """extra: exploratory 'X:size' specs run on top of the pre-registered sweep choice."""
    runs = Path(runs)
    choice = json.loads((runs / "sweep_choice.json").read_text())
    specs = [(X, c["size_pct"], "confirmatory") for X, c in choice.items()]
    specs += [(s.split(":")[0], s.split(":")[1], "exploratory") for s in extra]
    rng = np.random.default_rng(0)
    result = {"choice": choice, "cells": {}, "verdicts": {}}
    print("| mask | size % | kind | " + " | ".join(TASKS) + " |")
    print("|---|---|---|" + "---|" * len(TASKS))
    for X, r, kind in specs:
        key = f"{X}@{r}"
        row = {t: cell(runs, X, r, t, rng) for t in TASKS}
        result["cells"][key] = row
        txt = [("-" if v is None else f"{v['drop_target']:+.1f} / {v['drop_random']:+.1f} / **{v['G']:+.1f}** "
                f"[{v['G_ci'][0]:+.1f}, {v['G_ci'][1]:+.1f}]") for v in row.values()]
        print(f"| {X} | {r} | {kind} | " + " | ".join(txt) + " |")
        print("|  | | with seed resampling | " + " | ".join(
            "-" if v is None else f"[{v['G_ci_seed'][0]:+.1f}, {v['G_ci_seed'][1]:+.1f}] seeds "
            + "/".join(f"{x:+.1f}" for x in v["G_per_seed"]) for v in row.values()) + " |")
        ability = X.split("_")[0]  # B_resid, B_modal: the B mask re-selected (T10)
        own = row[OWN[ability]]
        off = {t: v for t, v in row.items() if v and t != OWN[ability] and t != CROSS.get(ability)}
        meaningful = bool(own and own["G"] >= LIMIT and own["G_ci"][0] > 0)
        bad_off = [t for t, v in off.items() if abs(v["G"]) > LIMIT and not (v["G_ci"][0] <= 0 <= v["G_ci"][1])]
        result["verdicts"][key] = {"kind": kind, "meaningful_own_drop": meaningful,
                                   "off_target_violations": bad_off, "selective_lesion": meaningful and not bad_off}
    print("\ncells: target drop / mean random drop / **G** [95% CI], points")
    print(json.dumps(result["verdicts"], indent=1))

    if {"B", "C"} <= set(choice):
        rb, rc = choice["B"]["size_pct"], choice["C"]["size_pct"]
        ov = {}
        for r in sorted({rb, rc}):
            B, C = (np.load(runs / "masks" / x / f"target_{r}.npy") for x in "BC")
            RB, RC = (np.load(runs / "masks" / x / f"random_{r}_s0.npy") for x in "BC")
            A = np.load(runs / "masks" / "A" / f"target_{r}.npy")
            ov[r] = {"B_C": jaccard(B, C), "random_B_random_C": jaccard(RB, RC),
                     "A_B": jaccard(A, B), "A_C": jaccard(A, C)}
        result["overlap"] = ov
        print("\nmask overlap (Jaccard):", json.dumps(ov, indent=1))
    (runs / "test_result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
