"""Values for the method appendix that are not in cells.csv (\\val{app.*}); recomputed from mask and run files.

    python3 paper/scripts/make_vals_app.py   ->  paper/tables/vals_app.tex, vals_app.prov.csv
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import REPO, Vals

RUNS = REPO / "results" / "runs"
v = Vals("app")

# Rebuild check: the Face 5% mask rebuilt from attribution recomputed on other GPUs vs the original mask.
a = np.load(RUNS / "masks" / "B_media_excl" / "target_5.npy")
b = np.load(RUNS / "masks" / "B_media_excl_check" / "target_5.npy")
v.add("app.attr.rebuild.jaccard", f"{(a & b).sum() / (a | b).sum():.3f}", None,
      source="results/runs/masks/{B_media_excl,B_media_excl_check}/target_5.npy", note="Jaccard index")


def preds(folder, task):
    with open(RUNS / folder / f"{task}.test.jsonl", encoding="utf-8") as fh:
        return {r["id"]: r["pred"] for r in map(json.loads, fh)}


# Cross-hardware rerun of the Voice 1% target mask: share of voice-age items with the same answer.
old, new = preds("t14_test_media_C_media_excl2_target_1", "voice_age"), preds("t27_repro_C_media_excl2_target_1", "voice_age")
assert old.keys() == new.keys()
same = np.mean([old[k] == new[k] for k in old])
v.add("app.repro.voiceage", f"{100 * same:.1f}", None,
      source="results/runs/{t14_test_media,t27_repro}_C_media_excl2_target_1/voice_age.test.jsonl",
      note=f"{len(old)} items, {int(round((1 - same) * len(old)))} differ")
v.write()
print({k: t for k, t, *_ in v.items})
