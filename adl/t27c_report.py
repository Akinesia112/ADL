"""T27c report: Daily-Omni under A, B and C versus their random masks, with the pre-registered verdicts.

    python -m adl.t27c_report results/runs > results/runs/t27c_report.md
Reads runs/t27_intact, runs/t27_<family>_{target,random}_*/daily_omni.jsonl, and results/runs/t27/{meta,tags}.json.
G = target accuracy - mean of the 3 random masks, in points; drops are negative. 95% intervals: 2,000
bootstrap draws over videos (all questions of a drawn video come along). Families with missing runs are skipped.
"""
import json
import sys
from pathlib import Path

import numpy as np

FAMILIES = {"A": ("A_media_spec", "5", "scene"), "B": ("B_media_excl", "5", "face_emotion"),
            "C": ("C_media_excl2", "1", "voice_emotion"), "B 1%": ("B_media_excl", "1", "face_emotion")}
TYPES = ["Event Sequence", "AV Event Alignment", "Context understanding", "Reasoning", "Inference", "Comparative"]
TYPE_ZH = {"Event Sequence": "事件順序", "AV Event Alignment": "影音事件對齊", "Context understanding": "情境理解",
           "Reasoning": "推理", "Inference": "推論", "Comparative": "比較"}
TAG_ZH = {"scene": "場景", "face_emotion": "看臉情緒", "voice_emotion": "聽聲情緒"}
DRAWS, MIN_TAGGED, LIMIT, FLOOR = 2000, 40, -5.0, 0.50


def correct(path, ids, key="pred"):
    recs = {r["id"]: r for r in map(json.loads, open(path))}
    missing = [i for i in ids if i not in recs]
    if missing:
        return None
    return np.array([recs[i].get(key) == recs[i]["label"] for i in ids], dtype=float)


def video_counts(videos, seed=0):
    """(DRAWS, n_videos) counts of each video in each bootstrap draw, and the item -> video index."""
    uniq, inv = np.unique(videos, return_inverse=True)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), (DRAWS, len(uniq)))
    counts = np.zeros((DRAWS, len(uniq)))
    np.add.at(counts, (np.repeat(np.arange(DRAWS), len(uniq)), picks.ravel()), 1)
    return counts, inv


def effect(diff, sel, counts, inv):
    """Mean of diff over the selected items, in points, with its bootstrap draws."""
    num = np.bincount(inv, weights=diff * sel, minlength=counts.shape[1])
    den = np.bincount(inv, weights=sel.astype(float), minlength=counts.shape[1])
    point = 100 * num.sum() / den.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = 100 * (counts @ num) / (counts @ den)
    return point, draws


def ci(draws):
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def keeps(point, lo, hi):
    """T8 rule for other tasks, on drops: G >= -5, or the interval contains 0."""
    return point >= LIMIT or lo <= 0 <= hi


def num(x):
    return f"{x + 0.0:+.1f}".replace("-0.0", "+0.0").replace("-", "−")


def fmt(point, lo, hi):
    return f"{num(point)} [{num(lo)}, {num(hi)}]"


def letter_share(path):
    preds = [r["pred"] for r in map(json.loads, open(path))]
    return [100 * preds.count(c) / len(preds) for c in "ABCD"]


def main(runs):
    runs = Path(runs)
    here = Path(__file__).resolve().parent.parent / "results/runs/t27"
    meta = json.load(open(here / "meta.json"))
    tags = {k: {t: v >= 2 for t, v in votes.items()} for k, votes in json.load(open(here / "tags.json"))["votes"].items()}
    ids = sorted(meta)
    videos = np.array([meta[i][0] for i in ids])
    types = np.array([meta[i][1] for i in ids])
    durs = np.array([meta[i][2] for i in ids])
    counts, inv = video_counts(videos)

    intact = correct(runs / "t27_intact/daily_omni.jsonl", ids)
    if intact is None:
        sys.exit("t27_intact is incomplete")
    intact_logit = correct(runs / "t27_intact/daily_omni.jsonl", ids, "logit_pred")
    print("# T27c Daily-Omni 報告\n")
    print(f"{len(ids):,} 題，{len(np.unique(videos))} 段影片。完整模型正確率 {100 * intact.mean():.1f}%"
          f"（第一個 token 的字母分數 {100 * intact_logit.mean():.1f}%；官方報告 62.07%；機率 25%）。")
    print(f"判準 0（完整模型至少 50%）：{'成立' if intact.mean() >= FLOOR else '不成立，整個 T27c 無法判讀'}。\n")
    print("G = 目標正確率 − 3 組隨機的平均，單位是百分點，負的表示掉。區間是以影片為單位重抽 2,000 次的 95% 區間。\n")

    rows, verdicts = [], {}
    for fam, (folder, pct, tag) in FAMILIES.items():
        paths = [runs / f"t27_{folder}_target_{pct}/daily_omni.jsonl"] + \
                [runs / f"t27_{folder}_random_{pct}_s{s}/daily_omni.jsonl" for s in range(3)]
        if not all(p.exists() for p in paths):
            print(f"- {fam}：還沒跑完，跳過。")
            continue
        got = [correct(p, ids) for p in paths]
        got_logit = [correct(p, ids, "logit_pred") for p in paths]
        if any(g is None for g in got):
            print(f"- {fam}：還沒跑完，跳過。")
            continue
        target, rand = got[0], np.mean(got[1:], 0)
        diff = target - rand
        everyone = np.ones(len(ids), bool)
        g, gd = effect(diff, everyone, counts, inv)
        gl, gld = effect(got_logit[0] - np.mean(got_logit[1:], 0), everyone, counts, inv)
        vs_intact, vid = effect(target - intact, everyone, counts, inv)
        res = {"n": len(ids), "intact": 100 * intact.mean(), "target": 100 * target.mean(),
               "random": [100 * x.mean() for x in got[1:]], "G": (g, *ci(gd)), "G_logit": (gl, *ci(gld)),
               "vs_intact": (vs_intact, *ci(vid))}
        res["rule1"] = keeps(*res["G"])
        res["types"] = {}
        for t in TYPES:
            sel = types == t
            p, d = effect(diff, sel, counts, inv)
            res["types"][t] = (int(sel.sum()), p, *ci(d), keeps(p, *ci(d)))
        res["durs"] = {}
        for t in ("30s", "60s"):
            sel = durs == t
            p, d = effect(diff, sel, counts, inv)
            res["durs"][t] = (int(sel.sum()), p, *ci(d))
        res["tags"] = {}
        for t in ("scene", "face_emotion", "voice_emotion"):
            sel = np.array([tags[i][t] for i in ids])
            p_in, d_in = effect(diff, sel, counts, inv)
            p_out, d_out = effect(diff, ~sel, counts, inv)
            delta = d_in - d_out
            res["tags"][t] = (int(sel.sum()), p_in, *ci(d_in), p_out, p_in - p_out, *ci(delta))
        n_tag, _, _, _, _, dpt, dlo, dhi = res["tags"][tag]
        res["rule3"] = None if n_tag < MIN_TAGGED else (dpt <= LIMIT and dhi < 0)
        verdicts[fam] = res
        rows.append(fam)

    if not rows:
        return
    print("\n## 整體（判準 1）\n")
    print("| 遮罩 | 完整模型 | 目標 | 3 組隨機 | G | 第一個 token 的 G | 目標 − 完整模型 | 判準 1 |")
    print("|---|---|---|---|---|---|---|---|")
    for fam in rows:
        r = verdicts[fam]
        print(f"| {fam} | {r['intact']:.1f}% | {r['target']:.1f}% | {' / '.join(f'{x:.1f}' for x in r['random'])} | "
              f"**{fmt(*r['G'])}** | {fmt(*r['G_logit'])} | {fmt(*r['vs_intact'])} | {'成立' if r['rule1'] else '不成立'} |")

    print("\n## 六種題型（判準 2，只描述）\n")
    print("| 題型 | 題數 | " + " | ".join(f"{f} 的 G" for f in rows) + " |")
    print("|---|---|" + "---|" * len(rows))
    for t in TYPES:
        n = verdicts[rows[0]]["types"][t][0]
        cells = []
        for f in rows:
            _, p, lo, hi, ok = verdicts[f]["types"][t]
            cells.append(fmt(p, lo, hi) + ("" if ok else " ⚠"))
        print(f"| {TYPE_ZH[t]} | {n} | " + " | ".join(cells) + " |")
    print("\n⚠ 表示超出第 1 條的標準（G < −5 而且區間不含 0）。")

    print("\n## 影片長度（只描述）\n")
    print("| 長度 | 題數 | " + " | ".join(f"{f} 的 G" for f in rows) + " |")
    print("|---|---|" + "---|" * len(rows))
    for t in ("30s", "60s"):
        n = verdicts[rows[0]]["durs"][t][0]
        print(f"| {t} | {n} | " + " | ".join(fmt(*verdicts[f]["durs"][t][1:]) for f in rows) + " |")

    print("\n## 相關題（判準 3）\n")
    print(f"Δ = G(相關題) − G(其他題)。相關題少於 {MIN_TAGGED} 題時只描述。\n")
    print("| 遮罩 | 標記 | 題數 | G(標記題) | G(其他題) | Δ | 判準 3 |")
    print("|---|---|---|---|---|---|---|")
    for fam in rows:
        for t in ("scene", "face_emotion", "voice_emotion"):
            n, p_in, lo, hi, p_out, dpt, dlo, dhi = verdicts[fam]["tags"][t]
            own = t == FAMILIES[fam][2]
            verdict = "" if not own else (f"只描述（不到 {MIN_TAGGED} 題）" if verdicts[fam]["rule3"] is None
                                         else ("成立" if verdicts[fam]["rule3"] else "不成立"))
            print(f"| {fam} | {TAG_ZH[t]}{'（對應）' if own else ''} | {n} | {fmt(p_in, lo, hi)} | {num(p_out)} | "
                  f"{fmt(dpt, dlo, dhi)} | {verdict} |")

    print("\n## 每個字母被選的比例（%，只描述）\n")
    print("| 跑次 | A | B | C | D |")
    print("|---|---|---|---|---|")
    labels = [r["label"] for r in map(json.loads, open(runs / "t27_intact/daily_omni.jsonl"))]
    print("| 正確答案 | " + " | ".join(f"{100 * labels.count(c) / len(labels):.1f}" for c in "ABCD") + " |")
    print("| 完整模型 | " + " | ".join(f"{x:.1f}" for x in letter_share(runs / "t27_intact/daily_omni.jsonl")) + " |")
    for fam in rows:
        folder, pct, _ = FAMILIES[fam]
        rand = np.mean([letter_share(runs / f"t27_{folder}_random_{pct}_s{s}/daily_omni.jsonl") for s in range(3)], 0)
        target = letter_share(runs / f"t27_{folder}_target_{pct}/daily_omni.jsonl")
        print(f"| {fam} | " + " | ".join(f"{x:.1f}" for x in target) + " |")
        print(f"| {fam} 的 3 組隨機平均 | " + " | ".join(f"{x:.1f}" for x in rand) + " |")

    print("\n## 判定\n")
    for fam in rows:
        r = verdicts[fam]
        if r["rule1"]:
            text = "整體沒有變笨（判準 1 成立）。"
        elif r["rule3"]:
            text = "整體有下降，但集中在相關題。"
        elif r["rule3"] is None:
            text = f"整體有下降（判準 1 不成立）；相關題不到 {MIN_TAGGED} 題，判準 3 無法判定。"
        else:
            text = "有一般性的損傷（判準 1 不成立，判準 3 沒有成立）。"
        print(f"- **{fam}**：{text}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
