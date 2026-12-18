"""Rank shared post-stimulus neurons from T11 loc and optionally MELD train."""
import json
import sys
from pathlib import Path

import numpy as np

from .select import layer_matched_random, top_fraction

CONTROLS = ("scene", "object", "voice_age", "voice_sex", "voice_age_answers")


def post(path):
    meta = json.loads((path / "meta.json").read_text())
    data = np.load(path / "attr.npy", mmap_mode="r")
    assert meta["split"] == "loc" and np.load(path / "done.npy").all()
    assert len(data) == len(meta["ids"]) and data.shape[2:] == (28, 18944)
    x = data[:, meta["groups"].index("post")].mean(axis=0, dtype=np.float64)
    assert np.isfinite(x).all() and x.std() > 0
    print(path.name, len(data), flush=True)
    return x / x.std()


def build(root, out, text=None):
    out.mkdir(exist_ok=True, parents=True)
    face, voice = [post(root / f"{m}_emotion.loc") for m in ("face", "voice")]
    score = np.minimum(face, voice)
    overlap = (top_fraction(face, .01) & top_fraction(voice, .01)).sum()
    controls = [abs(post(root / f"{name}.loc")) for name in CONTROLS]
    if text is None:
        for control in controls:
            score[top_fraction(control, .1)] = -np.inf
        variants = [("D", .001), ("D1", .01)]
        columns = dict(face=face, voice=voice, minimum=score)
        table = "ranking.tsv"
    else:
        x = np.load(text).astype(np.float64)
        assert x.shape == score.shape and np.isfinite(x).all() and x.std() > 0
        x /= x.std()
        penalty = np.maximum.reduce(controls)
        score = np.minimum(score, x) - penalty
        variants = [("E", .001)]
        columns = dict(face=face, voice=voice, text=x, penalty=penalty, score=score)
        table = "ranking_e.tsv"
    print("Top 1% overlap before exclusions", overlap, "eligible", (score > 0).sum())
    for name, frac in variants:
        mask = top_fraction(score, frac) & (score > 0)
        assert score[mask].min() > 0
        np.save(out / f"{name}.npy", mask)
        for s in range(3):
            np.save(out / f"{name}_s{s}.npy", layer_matched_random(mask, s))
        print(name, int(mask.sum()), "minimum", score[mask].min())
    ids = np.flatnonzero(mask)
    ij = np.unravel_index(ids[np.argsort(-score.ravel()[ids])], score.shape)
    np.savetxt(out / table, np.column_stack([*ij, *[x[ij] for x in columns.values()]]),
               fmt=["%d", "%d"] + ["%.8g"] * len(columns), delimiter="\t",
               header="\t".join(["layer", "gate", *columns]), comments="")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
