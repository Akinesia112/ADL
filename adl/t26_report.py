"""T26 report: effect of each mask family vs its 3 random masks, cluster bootstrap, pre-registered verdicts.

    python -m adl.t26_report results/runs/t26 > results/runs/t26_report.md
Drops are negative (points of accuracy). Clusters: reference actor (RAVDESS), reference dialogue (text), item (TREC).
"""
import json
import sys
from pathlib import Path

import numpy as np

FAMS = ["E", "D1", "B", "C", "E_ar"]
TASKS = ["a_face", "a_voice", "a_meld", "a_cped", "b_face", "b_voice", "b_meld", "b_cped",
         "c_face", "c_voice", "c_sentence", "c_trec"]
NAMES = {"a_face": "五選一 看臉", "a_voice": "五選一 聽聲", "a_meld": "五選一 英文", "a_cped": "五選一 中文",
         "b_face": "情緒配對 看臉", "b_voice": "情緒配對 聽聲", "b_meld": "情緒配對 英文", "b_cped": "情緒配對 中文",
         "c_face": "同一人 看臉", "c_voice": "同一人 聽聲", "c_sentence": "同一句 聽聲", "c_trec": "同類問題 文字"}
FLOOR = {"a": 0.35, "b": 0.60, "c": 0.60}


def load(path):
    rows = [json.loads(l) for l in open(path)]
    truth = np.array([r["order"].index(r["label"]) if "order" in r else r["answer"] for r in rows])
    arms = list(rows[0]["logits"])
    logits = {a: np.array([r["logits"][a] for r in rows]) for a in arms}
    groups = np.array([str(r["group"]) for r in rows])
    return rows, truth, logits, groups


def auroc(scores, truth):
    """Mean one-vs-rest AUROC of item-centred scores (T22 definition)."""
    c = scores - scores.mean(1, keepdims=True)
    out = []
    for k in range(scores.shape[1]):
        pos, neg = c[truth == k, k], c[truth != k, k]
        if len(pos) and len(neg):
            out.append(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))
    return float(np.mean(out))


def boot_idx(groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    for _ in range(n):
        yield np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])


def task_stats(path):
    rows, truth, logits, groups = load(path)
    correct = {a: (l.argmax(1) == truth).astype(float) for a, l in logits.items()}
    out = dict(n=len(rows), groups=len(np.unique(groups)), intact=correct["intact"].mean())
    five = logits["intact"].shape[1] == 5
    if not five:
        out["pick1"] = float((logits["intact"].argmax(1) == 0).mean())
    else:
        out["auc_intact"] = auroc(logits["intact"], truth)
    draws = list(boot_idx(groups))
    for f in FAMS:
        if f not in logits:
            continue
        rand = [f"{f}_s{i}" for i in range(3)]
        diff = correct[f] - np.mean([correct[r] for r in rand], 0)
        g = 100 * diff.mean()
        ci = np.percentile([100 * diff[i].mean() for i in draws], [2.5, 97.5])
        d = dict(G=g, lo=ci[0], hi=ci[1], acc=correct[f].mean(), rand=np.mean([correct[r].mean() for r in rand]))
        if not five:
            d["pick1"] = float((logits[f].argmax(1) == 0).mean())
        else:
            d["auc"] = auroc(logits[f], truth)
            d["dauc"] = d["auc"] - np.mean([auroc(logits[r], truth) for r in rand])
        out[f] = d
    return out


def passes_drop(d):
    return d["G"] <= -5 and d["hi"] < 0


def passes_keep(d):
    return abs(d["G"]) <= 5 or d["lo"] <= 0 <= d["hi"]


def main(folder):
    folder = Path(folder)
    stats = {t: task_stats(folder / f"{t}.jsonl") for t in TASKS if (folder / f"{t}.jsonl").exists()}
    print("| 題組 | 題數（群） | 完整模型 | " + " | ".join(FAMS) + " |")
    print("|---|---|---|" + "---|" * len(FAMS))
    for t, s in stats.items():
        cells = []
        for f in FAMS:
            d = s.get(f)
            cells.append(f"{d['G']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]" if d else "")
        extra = f"，AUROC {s['auc_intact']:.3f}" if "auc_intact" in s else f"，選 1 {100 * s['pick1']:.0f}%"
        print(f"| {NAMES[t]} | {s['n']}（{s['groups']}） | {100 * s['intact']:.1f}%{extra} | " + " | ".join(cells) + " |")
    print()
    readable = {t: s["intact"] >= FLOOR[t[0]] for t, s in stats.items()}
    print("無法判讀（完整模型低於門檻）:", [NAMES[t] for t, ok in readable.items() if not ok] or "無")
    for f in ("E", "D1"):
        def rule(tasks, test):
            res = {}
            for t in tasks:
                if t not in stats:
                    res[t] = "缺"
                elif not readable[t]:
                    res[t] = "無法判讀"
                else:
                    res[t] = "過" if test(stats[t][f]) else "不過"
            return res
        r1 = rule(["a_face", "a_voice", "a_meld"], passes_drop)
        r2 = rule(["b_face", "b_voice", "b_meld"], passes_drop)
        r3 = rule(["c_face", "c_voice", "c_sentence", "c_trec"], passes_keep)
        print(f"\n{f}: 1 排除偏好中性 {r1}\n   2 排除情緒詞 {r2}\n   3 排除一般作答 {r3}")
    pc = {"B→b_face": passes_drop(stats["b_face"]["B"]) if "b_face" in stats else None,
          "C→b_voice": passes_drop(stats["b_voice"]["C"]) if "b_voice" in stats else None}
    print("\n陽性對照:", pc)
    json.dump(stats, open(folder / "summary.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
