"""Interaction contrast of the double dissociation, \\val{inter.*}.

    python3 paper/scripts/make_vals_inter.py   ->  paper/tables/vals_inter.tex, vals_inter.prov.csv

Offline, from saved test predictions (no GPU). For lesion L and task k,
Delta(k | L) = Acc(L) - mean Acc(three layer-matched random lesions of L), in points.

    interaction = [Delta(face | Face-1%) - Delta(face | Voice-1%)]
                - [Delta(voice | Face-1%) - Delta(voice | Voice-1%)]

A double dissociation predicts a large negative value. The interval is the percentile interval of
2,000 bootstrap resamples of the 22 test actors, drawn once per resample for all eight Delta terms.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import REPO as ROOT, Vals, fmt_ci, signed

RUNS = ROOT / "results" / "runs"
LESIONS = {"B": "t14_test_media_B_media_excl", "C": "t14_test_media_C_media_excl2"}
TASKS = ["face_emotion", "voice_emotion"]


def correct(run, task):
    path = RUNS / run / f"{task}.test.jsonl"
    return {r["id"]: float(r["pred"] == r["label"]) for r in map(json.loads, open(path))}, path


def actor(item_id):
    return item_id.split("/")[1].split("_")[0]


def per_actor(lesion, task):
    """Per actor: sum over items of (target - mean of three random) and the item count."""
    tgt, path = correct(f"{LESIONS[lesion]}_target_1", task)
    rnd = [correct(f"{LESIONS[lesion]}_random_1_s{s}", task)[0] for s in range(3)]
    assert all(set(r) == set(tgt) for r in rnd)
    out = {}
    for i, c in tgt.items():
        d = c - sum(r[i] for r in rnd) / 3
        s, n = out.get(actor(i), (0.0, 0))
        out[actor(i)] = (s + d, n + 1)
    return out, path


cells, paths = {}, []
for L in LESIONS:
    for t in TASKS:
        cells[L, t], p = per_actor(L, t)
        paths.append(str(p.relative_to(ROOT)))
actors = sorted(cells["B", "face_emotion"])
assert all(sorted(c) == actors for c in cells.values()) and len(actors) == 22


def delta(L, t, idx):
    s = sum(cells[L, t][actors[i]][0] for i in idx)
    n = sum(cells[L, t][actors[i]][1] for i in idx)
    return 100 * s / n


def interaction(idx):
    return (delta("B", "face_emotion", idx) - delta("C", "face_emotion", idx)) \
        - (delta("B", "voice_emotion", idx) - delta("C", "voice_emotion", idx))


full = list(range(len(actors)))
rng = np.random.default_rng(0)
boots = [interaction(rng.integers(0, len(actors), len(actors))) for _ in range(2000)]
lo, hi = np.percentile(boots, [2.5, 97.5])

# The four cells must reproduce the main table (cells.csv): -16.2, -0.9, -1.1, -13.9.
got = [round(delta(L, t, full), 1) for L in "BC" for t in TASKS]
assert got == [-16.2, -0.9, -1.1, -13.9], got

v = Vals("inter")
src = "; ".join(sorted(set(p.rsplit("/", 2)[0] for p in paths)))
v.add("inter.d", signed(interaction(full)), None, source=src,
      note="interaction of Face-1%/Voice-1% x facial/vocal emotion, points")
v.add("inter.ci", fmt_ci(lo, hi), None, source=src, note="2,000 bootstrap resamples of 22 test actors, seed 0")
v.write()
print(f"interaction {interaction(full):.2f} [{lo:.2f}, {hi:.2f}]")
