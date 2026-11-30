"""T7: val sweep table and the pre-registered choice of mask size per ability.

    python -m adl.sweep_report results/runs

drop = 100 * (baseline accuracy - masked accuracy) on the same items; G = target drop - random drop.
Rule (docs/test-plan.md, written before the sweep ran): for each ability pick the size with the
largest own-task G among sizes whose |G| on every constraint task is <= 5 points; if none qualifies,
take the size with the largest own G - max constraint |G|.
"""
import json
import sys
from pathlib import Path

FRACS = ["0.1", "0.25", "0.5", "1", "2", "5", "10"]
TASKS = ["scene", "face_emotion", "voice_emotion"]
OWN = {"A": "scene", "B": "face_emotion", "C": "voice_emotion"}
CONSTRAINTS = {"A": ["face_emotion", "voice_emotion"], "B": ["scene"], "C": ["scene"]}
LIMIT = 5.0


def correct(path):
    return {r["id"]: r["pred"] == r["label"] for r in map(json.loads, open(path))}


def drop(runs, tag, task, split="val"):
    """Accuracy drop in points against the intact model on exactly the masked run's items."""
    path = runs / tag / f"{task}.{split}.jsonl"
    if not path.exists():
        return None
    masked = correct(path)
    base = correct(runs / "baseline" / f"{task}.{split}.jsonl")
    ids = [i for i in masked if i in base]
    return 100 * sum(base[i] - masked[i] for i in ids) / len(ids)


def main(runs):
    runs = Path(runs)
    choice = {}
    for X in "ABC":
        print(f"\n### mask {X} (own task {OWN[X]})\n")
        print("| size % | " + " | ".join(f"{t} target / random / G" for t in TASKS) + " |")
        print("|---|" + "---|" * len(TASKS))
        rows = {}
        for f in FRACS:
            cells, g = [], {}
            for t in TASKS:
                dt = drop(runs, f"sweep_{X}_target_{f}", t)
                dr = drop(runs, f"sweep_{X}_random_{f}_s0", t)
                if dt is None or dr is None:
                    cells.append("-")
                    continue
                g[t] = dt - dr
                cells.append(f"{dt:+.1f} / {dr:+.1f} / **{g[t]:+.1f}**")
            print(f"| {f} | " + " | ".join(cells) + " |")
            if all(t in g for t in TASKS):
                rows[f] = g
        ok = {f: g for f, g in rows.items() if all(abs(g[c]) <= LIMIT for c in CONSTRAINTS[X])}
        if ok:
            pick = max(ok, key=lambda f: ok[f][OWN[X]])
            why = f"largest own G among sizes with constraint |G| <= {LIMIT}"
        elif rows:
            pick = max(rows, key=lambda f: rows[f][OWN[X]] - max(abs(rows[f][c]) for c in CONSTRAINTS[X]))
            why = "no size met the constraint; largest own G minus worst constraint |G|"
        else:
            continue
        choice[X] = {"size_pct": pick, "own_G": rows[pick][OWN[X]], "G": rows[pick], "rule": why}
        print(f"\n-> {X}: {pick}% ({why}); own G {rows[pick][OWN[X]]:+.1f}")
    (runs / "sweep_choice.json").write_text(json.dumps(choice, indent=1))
    print("\n" + json.dumps(choice, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
