"""T27d size sweep table: G of A_media_spec, B_media_excl and C_media_excl2 at every mask size, T8 test items.

    python -m adl.size_sweep_report results/runs [PREFIX]

PREFIX defaults to t14_test_media; t27rep_test_media is the same sweep at 0.1, 0.5 and 20% rerun on other GPUs.

G = target drop - mean random drop, in points (positive = worse), with the pre-registered actor/image
bootstrap CI. Unlike adl.t11_report it also reports a size whose random seeds are not all done yet,
marked by its seed count, so a sweep cut short still gives a table. The T8 verdict (own G >= 5 with CI
above 0; every other task |G| <= 5 or CI containing 0) is printed only for sizes with all three seeds.
"""
import sys
from pathlib import Path

import numpy as np

from .test_report import correct, unit

SIZES = ["0.1", "0.25", "0.5", "1", "2", "5", "10", "20"]
ADDED = ["0.01", "50"]  # bootstrapped after every SIZES row, so the committed SIZES CIs keep their draws
TASKS = ["scene", "object", "face_emotion", "voice_emotion", "face_sex", "voice_sex", "voice_sentence",
         "face_age", "voice_age"]
OWN = {"A_media_spec": "scene", "B_media_excl": "face_emotion", "C_media_excl2": "voice_emotion"}
PREFIX, SPLIT, LIMIT, N_BOOT = "t14_test_media", "test", 5.0, 2000


def g_cell(runs, X, r, task, rng):
    """G and its bootstrap CI over the random seeds that are done; None without a target and one seed."""
    target = runs / f"{PREFIX}_{X}_target_{r}" / f"{task}.{SPLIT}.jsonl"
    seeds = [p for s in range(3) if (p := runs / f"{PREFIX}_{X}_random_{r}_s{s}" / f"{task}.{SPLIT}.jsonl").exists()]
    if not target.exists() or not seeds:
        return None
    base, t, rnd = correct(runs / "baseline" / f"{task}.{SPLIT}.jsonl"), correct(target), [correct(p) for p in seeds]
    ids = sorted(set(base).intersection(t, *rnd))
    b = np.array([base[i] for i in ids])
    tt = np.array([t[i] for i in ids])
    rr = np.array([[c[i] for i in ids] for c in rnd]).mean(0)
    units = np.array([unit(i) for i in ids])
    index = [np.flatnonzero(units == u) for u in np.unique(units)]

    def g(sel):
        return 100 * ((b[sel] - tt[sel]).mean() - (b[sel] - rr[sel]).mean())

    boots = [g(np.concatenate([index[k] for k in rng.integers(len(index), size=len(index))])) for _ in range(N_BOOT)]
    return {"G": g(np.arange(len(ids))), "ci": np.percentile(boots, [2.5, 97.5]), "seeds": len(seeds), "n": len(ids)}


def row(runs, X, own, r, rng):
    cells = {t: g_cell(runs, X, r, t, rng) for t in TASKS}
    if cells[own] is None:
        return f"| {r} | - | not run | | | |"
    o = cells[own]
    others = {t: c for t, c in cells.items() if t != own and c is not None}
    worst = max(others, key=lambda t: abs(others[t]["G"])) if others else None
    over = [t for t, c in others.items() if not (abs(c["G"]) <= LIMIT or c["ci"][0] <= 0 <= c["ci"][1])]
    seeds = min(c["seeds"] for c in cells.values() if c is not None)
    done = seeds == 3 and len(others) == len(TASKS) - 1
    meaningful = o["G"] >= LIMIT and o["ci"][0] > 0
    verdict = ("yes" if meaningful and not over else "no") if done else "(needs 3 seeds, all tasks)"
    return (f"| {r} | {seeds} | {o['G']:+.1f} [{o['ci'][0]:+.1f}, {o['ci'][1]:+.1f}] | "
            + (f"{worst} {others[worst]['G']:+.1f}" if worst else "-")
            + f" | {', '.join(over) or '-'} | {verdict} |")


def main(runs, prefix=PREFIX):
    global PREFIX
    PREFIX, runs, rng = prefix, Path(runs), np.random.default_rng(0)
    rows = {(X, r): row(runs, X, own, r, rng) for sizes in (SIZES, ADDED) for X, own in OWN.items() for r in sizes}
    for X, own in OWN.items():
        print(f"\n### {X} (own task {own}), zeroed at the media tokens, T8 test items\n")
        print("| size % | seeds | own G [95% CI] | largest other |G| | off-target over limit | selective (T8 rule) |")
        print("|---|---|---|---|---|---|")
        for r in sorted(SIZES + ADDED, key=float):
            print(rows[X, r])

if __name__ == "__main__":
    main(*sys.argv[1:])
