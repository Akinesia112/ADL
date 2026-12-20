"""Size sweep: masks at sizes adl.select never wrote (20%), rebuilt from a family's saved score.npy.

adl.select keeps the top `frac` of score.npy (exclusions are already -inf there) and draws layer-matched
random masks with seeds 0-2. This repeats exactly that, so no attribution download is needed. Before
writing, it rebuilds the family's existing 10% target and random masks and stops if any differs.
    python -m adl.extend_masks DIR [DIR ...] [--fracs 0.2]
Writes DIR/target_20.npy and DIR/random_20_s{0,1,2}.npy, and adds the size to DIR/masks.json
(split-half Jaccard needs the attributions, so it is left out).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .select import jaccard, layer_matched_random, top_fraction

SEEDS = 3


def check(d, score):
    """The saved 10% masks must come out of score.npy unchanged, or the new size is not comparable."""
    target = top_fraction(score, 0.1)
    assert (target == np.load(d / "target_10.npy")).all(), f"{d}: target_10 does not rebuild from score.npy"
    for s in range(SEEDS):
        assert (layer_matched_random(target, s) == np.load(d / f"random_10_s{s}.npy")).all(), \
            f"{d}: random_10_s{s} does not rebuild"


def extend(d, fracs):
    score = np.load(d / "score.npy")
    check(d, score)
    info = json.loads((d / "masks.json").read_text())
    for frac in fracs:
        name = f"{frac * 100:g}"
        target = top_fraction(score, frac)
        assert np.isfinite(score[target]).all(), f"{d} {name}%: would pick excluded neurons"
        np.save(d / f"target_{name}.npy", target)
        for s in range(SEEDS):
            np.save(d / f"random_{name}_s{s}.npy", layer_matched_random(target, s))
        info["fracs"][name] = {
            "n": int(target.sum()), "per_layer": target.sum(1).tolist(), "min_t": float(score[target].min()),
            "split_half_jaccard": None,
            "random_jaccard": jaccard(layer_matched_random(target, 100), layer_matched_random(target, 101)),
            "built_by": "adl.extend_masks from score.npy"}
        print(f"{d.name} {name}%: n={target.sum()} min score {score[target].min():.3g} "
              f"layers {target.sum(1).tolist()}")
    (d / "masks.json").write_text(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="mask family directories holding score.npy")
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.2])
    a = ap.parse_args()
    for d in a.dirs:
        extend(Path(d), a.fracs)


if __name__ == "__main__":
    main()
