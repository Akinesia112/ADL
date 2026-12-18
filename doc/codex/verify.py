"""Run from the project root after saving the probe reports. Recompute scores by independent ranks."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent


def verify(path, result):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(set(r["id"] for r in rows)) == result["n"] == len(rows)
    assert Counter(r["label"] for r in rows) == result["labels"]
    assert len(set(r["group"] for r in rows)) == result["groups"]
    arms = {"intact": result["intact"]}
    for name, data in result["masks"].items():
        for k in ["auc", "acc", "invalid"]:
            assert np.isclose(data[k]["delta"], data[k]["target"] - np.mean(data[k]["random"]))
        for seed in range(-1, 3):
            arms[name if seed < 0 else f"{name}_s{seed}"] = {
                k: v["target"] if seed < 0 else v["random"][seed] for k, v in data.items() if isinstance(v, dict)}
    for key, expected in arms.items():
        logits = [dict(zip(r["order"], r["logits"][key])) for r in rows]
        acc = np.mean([max(l, key=l.get) == r["label"] for r, l in zip(rows, logits)])
        assert np.isclose(acc, expected["acc"])
        assert np.isclose(np.mean([r["first"][key] is None for r in rows]), expected["invalid"])
        aucs = []
        for k, p in result["labels"].items():
            scores = [len(l) * l[k] - sum(l.values()) for l in logits]
            ranks = rankdata(scores)
            hit = [r["label"] == k for r in rows]
            aucs.append((ranks[hit].sum() - p * (p + 1) / 2) / (p * (len(rows)-p)))
        assert np.isclose(np.mean(aucs), expected["auc"])
    return len(arms)


def main():
    for folder, report in (("scores", "t23_t24.json"), ("joint", "t25.json")):
        data = json.loads((HERE / report).read_text())
        assert len(data) == 12
        arms = sum(verify(HERE / folder / f"{t}.jsonl", r) for t, r in data.items())
        print(folder, arms, "task/condition pairs verified")
    for path in sorted((HERE / "scores").glob("*.jsonl")):
        def pairing(p):
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            return [{k: v for k, v in r.items() if k not in ("logits", "first")} for r in rows]
        assert pairing(path) == pairing(HERE / "joint" / path.name)
    print("All stimulus IDs, labels, groups, answer orders and token spans match across runs.")


if __name__ == "__main__":
    main()
