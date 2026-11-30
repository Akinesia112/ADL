"""T4 table: per-emotion recall drop (points) under each emotion mask, Zhao-style self vs cross.

    python -m adl.selfcross results/runs voice_emotion

Reads runs/baseline/<task>.val.summary.json and runs/t4_{conact,random}_<E>[_s0]/<task>.val.summary.json.
drop = 100 * (baseline recall - masked recall); positive means the mask hurt that emotion.
self = drop on the mask's own emotion; cross = mean drop on the other emotions.
"""
import json
import sys
from pathlib import Path

import numpy as np


def recall(run_dir, tag, task):
    return json.loads((run_dir / tag / f"{task}.val.summary.json").read_text())["per_class"]


def main(runs, task):
    runs = Path(runs)
    base = recall(runs, "baseline", task)
    emotions = sorted(base)
    for kind, suffix in [("conact", ""), ("random", "_s0")]:
        print(f"\n{kind}: rows = zeroed mask, columns = evaluated emotion, cells = recall drop in points")
        print("| mask | " + " | ".join(emotions) + " | self | cross | self - cross |")
        print("|---|" + "---|" * (len(emotions) + 3))
        selfs, crosses = [], []
        for e in emotions:
            path = runs / f"t4_{kind}_{e}{suffix}"
            if not path.exists():
                continue
            masked = recall(runs, path.name, task)
            drop = {x: 100 * (base[x] - masked[x]) for x in emotions}
            s, c = drop[e], float(np.mean([drop[x] for x in emotions if x != e]))
            selfs.append(s)
            crosses.append(c)
            print(f"| {e} | " + " | ".join(f"{drop[x]:+.0f}" for x in emotions) + f" | {s:+.1f} | {c:+.1f} | {s - c:+.1f} |")
        if selfs:
            print(f"| mean | " + " | " * len(emotions) + f"{np.mean(selfs):+.1f} | {np.mean(crosses):+.1f} | "
                  f"{np.mean(selfs) - np.mean(crosses):+.1f} |")
    print("\nbaseline recall: " + ", ".join(f"{e} {base[e]:.2f}" for e in emotions))


if __name__ == "__main__":
    main(*sys.argv[1:3])
