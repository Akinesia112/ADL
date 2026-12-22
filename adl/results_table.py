"""Every result in results/runs as one searchable table: an Excel workbook plus the same sheets as CSV.

    python -m adl.results_table            # writes results/tables/*.csv and results/tables/ADL_實驗總表.xlsx

Needs numpy, scipy and openpyxl, no GPU. All numbers are recomputed from the per-item predictions, not
copied from *.summary.json: nine test_C_* summaries were written before their run was finished.
G and G_AUROC are points, positive = worse than the random masks (the sign of docs/results-report.md;
README, the site, T22-T27c reports use the opposite sign). Every cell restarts its bootstrap generator,
so a CI can differ in the last decimals from a report that draws all its cells from one stream.

Every mask run must match one line of RULES, which says what experiment it belongs to; a new experiment
needs a line there and a row in results/tables/experiments.csv (edited by hand, read by this program).
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .emotion_auc import auc_draws
from .test_report import LIMIT, N_BOOT, SEEDS, unit

REPO = Path(__file__).resolve().parent.parent
RUNS, OUT = REPO / "results/runs", REPO / "results/tables"
URL = "https://github.com/Akinesia112/ADL/tree/main/results/runs/"

T8 = ["scene", "object", "face_emotion", "voice_emotion", "face_sex", "voice_sex", "voice_sentence",
      "face_age", "voice_age"]
RAV = ["face_emotion", "voice_emotion", "face_sex", "voice_sex", "voice_sentence"]  # T20b verdict tasks
NAME = {"scene": "場景", "object": "物體", "face_emotion": "看臉情緒", "voice_emotion": "聽聲情緒",
        "face_sex": "看臉性別", "voice_sex": "聽聲性別", "voice_sentence": "聽句子", "face_age": "看臉年齡",
        "voice_age": "聽聲年齡", "face_intensity": "看臉強度", "voice_intensity": "聽聲強度",
        "av_emotion": "影音情緒", "daily_omni": "Daily-Omni", "voice_emotion_hba": "聽聲情緒（HBA 格式）",
        "av_emotion_af": "影音情緒（聲音在前）", "conflict_emotion5": "衝突片段答臉的情緒（五選一）",
        "conflict_emotion": "衝突片段答臉的情緒（六選一）",
        "conflict_emotion_af": "衝突片段答臉的情緒（六選一，聲音在前）",
        "conflict_face_only": "衝突片段只看臉", "conflict_voice_only": "衝突片段只聽聲"}
T30_TASKS = [t for t in NAME if t.startswith("conflict") or t.endswith("_af")]  # judged in adl.t30_report
COLS = [t for t in NAME if t != "voice_emotion_hba" and t not in T30_TASKS]
OWN = {"A": ["scene"], "B": ["face_emotion"], "C": ["voice_emotion"], "BC": ["face_emotion", "voice_emotion"]}
WHERE = {None: "所有位置", "all": "所有位置", "media": "媒體 token", "video": "只關影片 token", "post": "媒體之後"}
SPLIT = {"test": "測試集", "val": "驗證集", "loc": "定位集", "all": "全部題目"}

MASKS = {
    "A": "場景對物體，Welch t", "B": "有情緒對中性的臉，Welch t", "C": "有情緒對中性的聲音，Welch t",
    "B_modal": "B 重挑：只平均媒體 token", "B_resid": "B 重挑：先對片長迴歸取殘差",
    "C_modal": "C 重挑：只平均媒體 token", "C_resid": "C 重挑：先對片長迴歸取殘差",
    "A_attr": "場景歸因，所有位置", "B_attr": "看臉歸因，所有位置", "C_attr": "聽聲歸因，所有位置",
    "A_last_desc": "場景對物體，只看最後一個 token（描述題）", "B_last_desc": "情緒對中性，只看最後一個 token（描述題）",
    "B_last_task": "情緒對中性，只看最後一個 token（情緒題）",
    "A_spec": "場景歸因 − 物體歸因，所有位置", "B_spec": "看臉歸因 − 聽聲歸因，所有位置",
    "C_spec": "聽聲歸因 − 看臉歸因，所有位置",
    "A_media": "場景歸因，只看圖片 token", "B_media": "看臉歸因，只看影片 token", "C_media": "聽聲歸因，只看音訊 token",
    "A_media_spec": "A 最終版：場景歸因 − 物體歸因，只看圖片 token",
    "B_media_excl": "B 最終版：看臉歸因，只看影片 token，排除聽聲前 10%",
    "B_media_spec": "看臉歸因 − 聽聲歸因，只看影片 token",
    "C_media_excl": "聽聲歸因，只看音訊 token，排除看臉前 10%",
    "C_media_excl2": "C 最終候選：聽聲歸因，只看音訊 token，排除看臉、聽聲性別、聽聲年齡、作答各前 10%",
    "BC_media": "B 最終版 5% 和 C 最終候選 1% 一起關",
    "B_media_excl_top5": "同 B 最終版，排除門檻 5%", "B_media_excl_top20": "同 B 最終版，排除門檻 20%",
    "C_media_excl2_top5": "同 C 最終候選，排除門檻 5%", "C_media_excl2_top20": "同 C 最終候選，排除門檻 20%",
    "B_all_excl": "看臉歸因，排除五份聲音歸因，在前文、媒體、題目三段各取前 10%",
}

PRE, SEC, POST, DESC, CHECK = "預先登記", "預先登記的次要項目", "看過結果才加", "只描述", "檢查用"
RAY, LIU, JT, ERIC = "rayhuang", "劉正皓", "jtss9", "ericson180312"
FINAL = "(A_media_spec|B_media_excl|C_media_excl2)"
# regex on "run prefix|mask|size": experiment, kind, owner, is it the record to cite, note. First match wins.
RULES = [
    (r"sweep\|.*", "T7", PRE, RAY, True, "粗掃，隨機遮罩只有 1 組"),
    (r"test\|(A\|5|B\|0\.1|C\|5)", "T8", PRE, RAY, True, ""),
    (r"test\|B\|5", "T8", POST, RAY, True, "看過驗證集才加的探索性項目"),
    (r"test\|B_(modal|resid)\|5", "T10", POST, RAY, True, "控制片長後重檢"),
    (r"logit_test\|[BC]\|5", "T10", CHECK, RAY, False, "T8 的重跑，加存選項分數。正確率以 test_* 為準，AUROC 看這裡"),
    (r"t10_val\|.*", "T10", PRE, RAY, True, ""),
    (r"t11_val\|[BC]_spec\|.*", "T11", POST, RAY, True, ""),
    (r"t11_(val|test)\|[BC]_.*", "T11", PRE, RAY, True, ""),
    (r"t11_test\|A_spec\|1", "T12", PRE, RAY, True, "只跑四題。其餘五題在 T13，完整判定看 T13"),
    (r"t11_(val|test)\|A_.*", "T12", PRE, RAY, True, ""),
    (r"t13_test\|A_spec\|1", "T13", PRE, RAY, True,
     "兩個情緒題沿用 t11_test_A_spec_1。合併判定：沒通過（聽句子 +7.5、聽聲性別 −6.7）"),
    (r"t14_val_\w+\|.*", "T14", PRE, RAY, True, ""),
    (r"t15_val_media\|.*", "T15", PRE, RAY, True, ""),
    (r"t14_test_media\|A_media(_spec)?\|5", "T15", PRE, RAY, True, ""),
    (r"t16_val_media\|.*", "T16", PRE, RAY, True, ""),
    (r"t14_test_media\|B_media_excl\|5", "T16", PRE, RAY, True, ""),
    (r"t17_val_media\|.*", "T17", PRE, RAY, True, ""),
    (r"t14_test_media\|C_media_excl\|1", "T17", PRE, RAY, True, ""),
    (r"t18_val_media\|.*", "T18", PRE, RAY, True, ""),
    (r"t14_test_media\|C_media_excl2\|5", "T18", PRE, RAY, True, "T18 的主要結果"),
    (r"t14_test_media\|C_media_excl2\|1", "T18", POST, RAY, True, "T18 的次要結果，看過驗證集才加"),
    (r"t19_test_fresh\|.*", "T19", PRE, RAY, True, "看過 T18 的 1% 才設計，換沒用過的題目重做"),
    (r"t14_test_media\|BC_media\|u", "T20", PRE, RAY, True, "T20a"),
    (r"t20_rav_media\|B_media_excl\|1", "T20", POST, RAY, True, "B 1% 是論文主結果的大小，看過 T27d 才補做；在 RTX 4500 Ada 上跑，原模型和 B 5% 在 RTX 4090"),
    (r"t21_test_media\|B_media_excl\|1", "T21", POST, RAY, True, "B 1% 是論文主結果的大小，看過 T27d 才補做；在 RTX 4500 Ada 上跑，原模型和 B 5% 在 RTX 4090"),
    (r"t29_test_video\|B_media_excl\|1", "T29", POST, RAY, True, "影音題只在影片 token 上關 B，聲音段完整；看過 T21 才設計"),
    (r"t29_rav_video\|B_media_excl\|1", "T29", DESC, RAY, True, "T29 在 RAVDESS 上的重複，只描述"),
    (r"t20_rav_media\|.*", "T20", PRE, RAY, True, "T20b，24 位新演員。強度題是 T20c，只描述；影音情緒題屬於 T21"),
    (r"t21_test_media\|.*", "T21", PRE, RAY, True, "主要看交互作用 I，見 t21_report_test.txt"),
    (rf"t14_test_media\|{FINAL}\|(0\.01|50)", "T27d", POST, RAY, True, "看過其他大小的結果才加"),
    (rf"t14_test_media\|{FINAL}\|.*", "T27d", DESC, LIU, True, "L40，T27d 的正式紀錄"),
    (r"t27rep_test_media\|.*", "T27d", CHECK, RAY, False, "換卡重跑。和劉正皓的 L40 結果重疊，以 L40 為準"),
    (r"t27_test_all\|.*", "T27a", PRE, JT, True, ""),
    (r"t27_test_media\|C_media_excl2_top5\|5", "T27b", SEC, ERIC, True,
     "照規則算通過，但只是因為聽聲年齡的區間太寬（+6.7 [−2.0, 14.6]），不能當證據"),
    (r"t27_test_media\|C_\w+\|5", "T27b", SEC, ERIC, True, ""),
    (r"t27_test_media\|.*", "T27b", PRE, ERIC, True, ""),
    (r"t27_repro\|.*", "T27b", CHECK, ERIC, False, "在 cml27 重跑排除門檻 10%。T27b 的 C 用這組比較，其他情況以原結果為準"),
    (r"t27\|B_media_excl\|1", "T27c", POST, RAY, True,
     "看過 T27c 的 5% 結果才補做，配 T27d 的 B 1%；在 RTX 4500 Ada 上跑，其他 13 次在 RTX 3090"),
    (r"t27\|.*", "T27c", PRE, RAY, True, "影片和聲音的 token 都關"),
    (r"t28_val_all\|.*", "T28", PRE, JT, True, "看過 T27a 測試集才設計"),
    (r"t28_test_fresh_all\|.*", "T28", PRE, JT, True, "看過 T27a 測試集才設計，用 T19 的新題目"),
    (r"t30_test_media\|.*", "T30", PRE, RAY, True,
     "臉和聲音情緒不同的拼接片段。正確率是「答臉的情緒」的比例，G 是這個比例比隨機少幾點；答聲音的比例和判定看 t30_report.txt"),
    (r"t31_test_media\|.*", "T31", PRE, RAY, True, "聲音放在影片前面，和同一張卡上重跑的先影片比較；判定看 t30_report.txt"),
]
OTHER = {  # runs that are not <prefix>_<mask>_{target,random}_<size>
    "baseline": ("T3", "原模型", ""), "logit_val_baseline": ("T10", "原模型", "加存選項分數"),
    "logit_test_baseline": ("T10", "原模型", "加存選項分數"),
    "baseline_v0_with_bad_clips": ("T3", "原模型", "勿引用：還沒剔除壞片段的舊版"),
    "t19_test_fresh_baseline": ("T19", "原模型", ""), "t20_rav_baseline": ("T20", "原模型", ""),
    "t21_test_baseline": ("T21", "原模型", ""), "t27_intact": ("T27c", "原模型", ""),
    "t13smoke_target_1": ("T13", "試跑", "勿引用：只有少數題目的試跑"),
    "t30_test_baseline": ("T30", "原模型", "衝突片段的正確率是「答臉的情緒」的比例；只看臉、只聽聲兩題是拆開的單一片段"),
    "t31_test_baseline": ("T31", "原模型", ""),
}
BASE = {"t19_test_fresh": "t19_test_fresh_baseline", "t28_test_fresh_all": "t19_test_fresh_baseline",
        "t20_rav_media": "t20_rav_baseline", "t21_test_media": "t21_test_baseline", "t27": "t27_intact",
        "t29_test_video": "t21_test_baseline", "t29_rav_video": "t20_rav_baseline",
        "t30_test_media": "t30_test_baseline", "t31_test_media": "t31_test_baseline"}


def parse(run):
    """(prefix, mask, size, "target" or "random", seed) of a mask run folder, or None."""
    m = re.fullmatch(r"(.+)_(target|random)_([\d.]+|u)(?:_s(\d))?", run)
    fam = m and max((x for x in MASKS if m[1].endswith("_" + x)), key=len, default=None)
    return (m[1][:-len(fam) - 1], fam, m[3], m[2], m[4]) if fam else None


def rule(prefix, mask, size):
    key = f"{prefix}|{mask}|{size}"
    for pattern, *what in RULES:
        if re.fullmatch(pattern, key):
            return what
    sys.exit(f"{key}: no line in RULES; add this experiment to adl/results_table.py and experiments.csv")


def read(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def plain(task):
    return task.removeprefix("rav_")


def point_ci(draws):
    """The estimate (row 0) and its 95% interval; rounded, so a bound that is 0 up to float noise is 0."""
    lo, hi = np.percentile(draws[1:], [2.5, 97.5])
    return round(float(draws[0]), 9) + 0.0, [round(float(x), 9) + 0.0 for x in (lo, hi)]


def rate(recs, ids, f):
    return float(np.mean([f(recs[i]) for i in ids]))


def cell(job):
    """One mask x size x task: accuracies, G and G_AUROC with bootstrap CIs over actors, images or videos."""
    prefix, mask, size, task, split, paths, base_path, keep = job
    base, arms = read(base_path), [read(p) for p in paths]
    ids = sorted(set(base).intersection(*arms))
    video = None
    if task == "daily_omni":
        video = json.loads((RUNS / "t27/meta.json").read_text(encoding="utf-8"))
        ids = [i for i in ids if keep is None or video[i][1] == keep]
    _, groups = np.unique([video[i][0] if video else unit(i) for i in ids], return_inverse=True)
    n_units = groups.max() + 1
    hit = np.array([[a[i]["pred"] == a[i]["label"] for i in ids] for a in arms], float)
    out = {"prefix": prefix, "mask": mask, "size": size, "task": task, "split": split, "kind": keep,
           "n": len(ids), "units": int(n_units), "base": rate(base, ids, lambda r: r["pred"] == r["label"]),
           "target": float(hit[0].mean()), "random": hit[1:].mean(1).tolist(),
           "invalid_t": rate(arms[0], ids, lambda r: r["pred"] is None)}
    emotion = "emotion" in task
    if emotion:
        out["neutral_b"], out["neutral_t"] = (rate(x, ids, lambda r: r["pred"] == "NEU") for x in (base, arms[0]))
    if len(arms) == 1:
        return out
    out["invalid_r"] = float(np.mean([rate(a, ids, lambda r: r["pred"] is None) for a in arms[1:]]))
    if emotion:
        out["neutral_r"] = float(np.mean([rate(a, ids, lambda r: r["pred"] == "NEU") for a in arms[1:]]))
    draws = np.random.default_rng(0).integers(n_units, size=(N_BOOT, n_units))
    weights = np.vstack([np.ones(n_units), np.apply_along_axis(np.bincount, 1, draws, minlength=n_units)])
    worse = 100 * (hit[1:].mean(0) - hit[0])
    g = weights @ np.bincount(groups, worse) / (weights @ np.bincount(groups))
    out["G"], out["G_ci"] = point_ci(g)
    if all("option_logits" in a[i] for a in arms for i in ids):
        labels = sorted(arms[0][ids[0]]["option_logits"])
        y = np.array([labels.index(arms[0][i]["label"]) for i in ids])
        auc = []
        for a in arms:
            lg = np.array([[a[i]["option_logits"][k] for k in labels] for i in ids])
            s = (len(labels) * lg - lg.sum(1, keepdims=True)) / (len(labels) - 1)  # as in adl.logit_report
            auc.append(np.nanmean(auc_draws(y, s, groups, weights)[:, np.isin(range(len(labels)), y)], axis=1))
        ga = 100 * (np.mean(auc[1:], axis=0) - auc[0])
        out["auc_t"], out["auc_r"] = float(auc[0][0]), float(np.mean([a[0] for a in auc[1:]]))
        out["GA"], out["GA_ci"] = point_ci(ga)
    return out


def within(c):
    """The T8 limit for a task that should not change."""
    return abs(c["G"]) <= LIMIT or c["G_ci"][0] <= 0 <= c["G_ci"][1]


def dropped(c):
    return c["G"] >= LIMIT and c["G_ci"][0] > 0


def summaries():
    """{(run folder, task, split): summary}; the split is "all" for Daily-Omni."""
    out = {}
    for p in sorted(RUNS.glob("*/*.jsonl")):
        if p.parent.name == "t26":
            continue
        task, _, split = p.name.removesuffix(".jsonl").partition(".")
        s = p.with_name(p.name.removesuffix(".jsonl") + ".summary.json")
        out[p.parent.name, task, split or "all"] = json.loads(s.read_text(encoding="utf-8")) if s.exists() else {}
    return out


def run_rows(runs):
    rows = []
    for (run, task, split), s in runs.items():
        recs = read(RUNS / run / (f"{task}.jsonl" if split == "all" else f"{task}.{split}.jsonl"))
        key = parse(run)
        if key:
            prefix, mask, size, kind, seed = key
            exp, _, owner, cite, note = rule(prefix, mask, size)
            kind = {"target": "目標遮罩", "random": "隨機遮罩"}[kind]
        else:
            mask = size = seed = ""
            owner, cite = RAY, True
            exp, kind, note = OTHER.get(run) or ("T4", "單一情緒（ConAct）" if "conact" in run else "隨機遮罩", "")
            if run not in OTHER and not run.startswith("t4_"):
                sys.exit(f"{run}: unknown run folder; add it to OTHER in adl/results_table.py")
        if "勿引用" in note:
            cite = False
        n = len(recs)
        if s.get("n", n) != n:
            note = "；".join(filter(None, [note, f"摘要檔過時，只算了 {s['n']} 題"]))
        rows.append({"實驗": exp, "資料夾": run, "種類": kind, "遮罩": mask, "大小 %": num(size), "隨機 seed": num(seed or ""),
                     "任務": NAME[plain(task)], "任務代號": task, "切分": SPLIT[split],
                     "歸零位置": "" if kind == "原模型" else WHERE[s.get("where")], "題數": n,
                     "正確率": rate(recs, recs, lambda r: r["pred"] == r["label"]),
                     "無效回答率": rate(recs, recs, lambda r: r["pred"] is None),
                     "答中性比例": rate(recs, recs, lambda r: r["pred"] == "NEU") if "emotion" in task else "",
                     "可引用": "是" if cite else "否", "負責人": owner, "顯卡": card(s.get("gpu")), "備註": note,
                     "連結": URL + run})
    return rows


def card(gpu):
    return (gpu or "").replace("NVIDIA ", "").replace("GeForce ", "").replace(" Generation", "")


def num(x):
    return float(x) if re.fullmatch(r"[\d.]+", x) else ("5+1" if x == "u" else x)


def jobs(runs):
    """The cells to compute: every target run with the random runs that exist for it."""
    out = []
    for run, task, split in runs:
        key = parse(run)
        if not key or key[3] != "target":
            continue
        prefix, mask, size = key[:3]
        name = f"{task}.jsonl" if split == "all" else f"{task}.{split}.jsonl"
        paths = [RUNS / run / name] + [p for s in range(SEEDS)
                                       if (p := RUNS / f"{prefix}_{mask}_random_{size}_s{s}" / name).exists()]
        base = RUNS / BASE.get(prefix, "baseline") / name
        kinds = [None]
        if task == "daily_omni":
            meta = json.loads((RUNS / "t27/meta.json").read_text(encoding="utf-8"))
            kinds += sorted({v[1] for v in meta.values()})
        out += [(prefix, mask, size, task, split, paths, base, k) for k in kinds]
    return out


def family(mask):
    return "BC" if mask.startswith("BC") else mask[0]


def verdict(mask, cells):
    """(verdict text, tasks out of range) from {plain task: cell}; the T8 rule, or T20b's and T27c's version of it."""
    if "daily_omni" in cells:
        return ("沒有整體變笨" if within(cells["daily_omni"]) else "有下降"), []
    if any(t in T30_TASKS for t in cells):
        return "不適用（看 t30_report.txt）", []
    if any("G" not in c for c in cells.values()):
        return "沒有隨機對照", []
    if set(cells) == {"av_emotion"}:
        return "不適用（看交互作用 I）", []
    own = OWN[family(mask)]
    bad = [t for t, c in cells.items() if t not in own and not t.endswith("_intensity") and t != "av_emotion"
           and not within(c)]
    rav = any(c["task"].startswith("rav_") for c in cells.values())
    need = RAV if rav else T8
    if any(len(c["random"]) < SEEDS for c in cells.values()):
        return "隨機不足 3 組", bad
    if any(t not in cells for t in need):
        return f"題目不齊（{sum(t in cells for t in need)}/{len(need)}）", bad
    return ("通過" if all(dropped(cells[t]) for t in own) and not bad else "沒通過"), bad


def tables(runs, cells):
    """The condition rows (one per mask, size and run prefix) and the cell rows."""
    by = defaultdict(list)
    for c in cells:
        by[c["prefix"], c["mask"], c["size"], c["split"]].append(c)
    order = {t: i for i, t in enumerate(NAME)}
    exps = {}
    for key in by:
        e = re.fullmatch(r"T(\d+)(\w?)", rule(*key[:3])[0])
        exps[key] = (int(e[1]), e[2], key[3] != "val", key[0], key[1], num(key[2]) if key[2] != "u" else 0)
    wide, long = [], []
    for key in sorted(by, key=exps.get):
        prefix, mask, size, split = key
        exp, kind, owner, cite, note = rule(prefix, mask, size)
        group = sorted(by[key], key=lambda c: (order[plain(c["task"])], c["kind"] or ""))
        main = {plain(c["task"]): c for c in group if c["kind"] is None}
        target = f"{prefix}_{mask}_target_{size}"
        used = [s for (run, _, sp), s in runs.items() if sp == split and parse(run) and parse(run)[:3] == key[:3]]
        where = " / ".join(sorted({WHERE[s.get("where")] for s in used}))
        cards = " / ".join(sorted({card(s.get("gpu")) for s in used}))
        rav = any(c["task"].startswith("rav_") for c in group)
        data = "Daily-Omni" if "daily_omni" in main else "RAVDESS" if rav else \
            "CREMA-D（含臉和聲音來自不同片段的題目）" if any(t.startswith("conflict") for t in main) else \
            "CREMA-D、Places365、Caltech-101"
        text, bad = verdict(mask, main)
        own = [t for t in OWN[family(mask)] if t in main] or \
            [t for t in ("daily_omni", "av_emotion", "av_emotion_af") if t in main]
        first = main[own[0]] if own else {}
        npy = RUNS / "masks" / mask / f"target_{size}.npy"
        head = {"實驗": exp, "可引用": "是" if cite else "否", "性質": kind, "負責人": owner, "遮罩": mask, "大小 %": num(size)}
        wide.append({"實驗": exp, "遮罩": mask, "大小 %": num(size), "歸零位置": where, "切分": SPLIT[split],
                     "可引用": head["可引用"], "判準": text, "性質": kind, "自身任務": "、".join(NAME[t] for t in own),
                     "自身 G": first.get("G", ""), "自身 G 下界": first.get("G_ci", [""])[0],
                     "自身 G 上界": first.get("G_ci", [""])[-1], "超出範圍的題": "、".join(NAME[t] for t in bad),
                     **{f"G {NAME[t]}": main[t].get("G", "") if t in main else "" for t in COLS},
                     "自身 G_AUROC": first.get("GA", ""), "負責人": owner, "備註": note, "遮罩說明": MASKS[mask],
                     "神經元數": int(np.load(npy).sum()) if npy.exists() else "", "題庫": data,
                     "隨機組數": max(len(c["random"]) for c in group), "顯卡": cards,
                     "目標遮罩資料夾": target, "連結": URL + target})
        for c in group:
            t = plain(c["task"])
            state = "" if "G" not in c else "不適用" if t.startswith("conflict") else \
                ("有意義的下降" if dropped(c) else "不到 5 點或區間含 0") if t in own and \
                t != "daily_omni" else ("在範圍內" if within(c) else "超出範圍")
            long.append({**head, "歸零位置": where, "切分": SPLIT[split], "題庫": data,
                         "任務": NAME[t] + (f"：{c['kind']}" if c["kind"] else ""), "任務代號": c["task"],
                         "自身任務": "是" if t in own and t != "daily_omni" else "", "題數": c["n"], "抽樣單位數": c["units"],
                         "原模型正確率": c["base"], "目標正確率": c["target"],
                         "隨機平均正確率": float(np.mean(c["random"])) if c["random"] else "",
                         "隨機各組正確率": " / ".join(f"{100 * x:.1f}" for x in c["random"]),
                         "G": c.get("G", ""), "G 下界": c.get("G_ci", [""])[0], "G 上界": c.get("G_ci", [""])[-1],
                         "範圍": state, "G_AUROC": c.get("GA", ""), "G_AUROC 下界": c.get("GA_ci", [""])[0],
                         "G_AUROC 上界": c.get("GA_ci", [""])[-1], "目標 AUROC": c.get("auc_t", ""),
                         "隨機 AUROC": c.get("auc_r", ""), "目標無效率": c["invalid_t"], "隨機無效率": c.get("invalid_r", ""),
                         "原模型答中性": c.get("neutral_b", ""), "目標答中性": c.get("neutral_t", ""),
                         "隨機答中性": c.get("neutral_r", ""), "顯卡": cards, "備註": note, "目標遮罩資料夾": target})
    return wide, long


def shared_rows():
    """T22-T26, whose statistics are committed as JSON: B and C on text, and the shared candidates D, D1, E."""
    rows = []
    what = {"meld": "英文情緒句（MELD）", "cped": "中文情緒句（CPED）", "trec": "文字分類（TREC）"}
    where = {"B_media": ("B", "只關引句"), "C_media": ("C", "只關引句"), "B_all": ("B", "整段"), "C_all": ("C", "整段")}

    def add(exp, task, mask, pos, n, groups, metric, intact, target, random, delta, ci, scale, src):
        worse = metric in ("正確率", "AUROC")  # a lower score is worse; the other rates have no direction
        lo, hi = (scale * x for x in ci) if ci else ("", "")
        rows.append({"實驗": exp, "題目": task, "遮罩": mask, "歸零位置": pos, "題數": n, "抽樣單位數": groups, "指標": metric,
                     "原模型": scale * intact, "目標": scale * target, "隨機平均": scale * random,
                     "目標 − 隨機": scale * delta, "下界": lo, "上界": hi, "G（正值＝變差）": -scale * delta if worse else "",
                     "來源": src})

    src = "doc/codex/t22_auc.json"
    for task, masks in json.loads((REPO / src).read_text(encoding="utf-8")).items():
        rav, fresh = task.startswith("rav_"), task.startswith("fresh_")
        name = NAME[plain(task.removeprefix("fresh_"))] + ("（RAVDESS）" if rav else "（T19 新題）" if fresh else "")
        for mask, v in masks.items():
            for k, metric in [("accuracy", "正確率"), ("macro_auc", "AUROC"), ("neutral", "答中性"), ("invalid", "無效回答")]:
                m = v[k]
                add("T22", name, mask, "媒體 token", v["n"], v["actors"], metric, m["intact"], m["target"], m["random"],
                    m["delta"], m["delta_ci"], 1, src)
    for src in ("doc/codex/t23_t24.json", "doc/codex/t25.json"):
        for task, v in json.loads((REPO / src).read_text(encoding="utf-8")).items():
            for mask, ms in v["masks"].items():
                exp = "T25" if mask == "E" else "T24" if mask.startswith("D") else "T23"
                name, pos = where.get(mask, (mask, "刺激之後"))
                for k, metric in [("acc", "正確率"), ("auc", "AUROC"), ("neutral", "答中性"), ("invalid", "無效回答")]:
                    if k in ms:
                        m = ms[k]
                        add(exp, what.get(task) or NAME[task], name, pos, v["n"], v["groups"], metric, v["intact"][k],
                            m["target"], np.mean(m["random"]), m["delta"], m["ci"], 100, src)
    src = "results/runs/t26/summary.json"
    form = {"a": "五選一（沒有中性）", "b": "情緒配對", "c": "非情緒配對"}
    kind = {"face": "看臉", "voice": "聽聲", "meld": "英文", "cped": "中文", "sentence": "同一句", "trec": "文字同類"}
    spot = {"B": "媒體或引句", "C": "媒體或引句", "E_ar": "參考之後"}  # where adl.t26 zeroes each arm
    for task, v in json.loads((REPO / src).read_text(encoding="utf-8")).items():
        part, _, k = task.partition("_")
        for mask in ("E", "D1", "B", "C", "E_ar"):
            if mask not in v:
                continue
            m, row = v[mask], ("T26", f"{form[part]} {kind[k]}", mask, spot.get(mask, "刺激之後"), v["n"], v["groups"])
            add(*row, "正確率", v["intact"], m["acc"], m["rand"], m["G"] / 100, [m["lo"] / 100, m["hi"] / 100], 100, src)
            if "auc" in m:
                add(*row, "AUROC", v["auc_intact"], m["auc"], m["auc"] - m["dauc"], m["dauc"], None, 100, src)
    return rows


NOTES = [
    ("先看這裡", "總表一列是一個條件（哪組神經元 × 關多少 × 哪次實驗），九題的 G 並排。要看某一題的區間、題數、AUROC，到「逐格明細」。"),
    ("G", "目標遮罩比 3 組同層、等量的隨機遮罩多掉的正確率，單位是點。所有工作表都統一成「正值＝變差」。"),
    ("正負號", "README、簡報、網頁、T22 到 T26 和 T27c 的報表把下降寫成負值，和這裡相反。「文字與共用神經元」的「目標 − 隨機」和區間保留原本的方向，G 欄才是統一後的方向。"),
    ("區間", "95%，重抽 2,000 次。抽樣單位：情緒、性別、年齡、句子題是演員，場景和物體是圖片，Daily-Omni 是影片。每格都重新設定亂數種子，所以和各實驗報表的區間會有小差異：98% 的格子差不到 0.5 點，最大 1.3 點。G 本身相同。"),
    ("判準（T8）", "通過：自身任務 G ≥ 5 而且區間下界 > 0，其他八題每題都 |G| ≤ 5 或區間包含 0。RAVDESS 用 T20b 的五題。Daily-Omni 只看整體：G ≤ 5 或區間包含 0。沒有做多重比較校正。"),
    ("判準和原報表", "判準欄是用這裡的區間重算的。「隨機不足 3 組」「題目不齊」「沒有隨機對照」的條件不判定。"),
    ("G_AUROC", "用選項分數算的 AUROC 掉分，扣掉隨機遮罩的掉分，單位是點。模型只是偏向某個答案時，這個數字不會變。沒有存選項分數的舊結果留空。"),
    ("可引用", "「否」代表檢查用的重跑、試跑或有問題的舊資料，同一條件另有正式紀錄。T27d 的 0.1%、0.5%、20% 有兩份，以劉正皓的 L40 為準，rayhuang 的換卡重跑標「否」。"),
    ("性質", "預先登記：結果出來之前就寫好判準。看過結果才加：事後或探索性，證據比較弱。只描述：沒有設判準。檢查用：確認流程或換機器。"),
    ("大小 %", "關掉的神經元占全部 530,432 個的百分比。5+1 是 B 的 5% 和 C 的 1% 一起關。"),
    ("歸零位置", "媒體 token：只在圖片、影片、聲音的 token 上關。媒體之後：只在題目和選項上關。所有位置：整段輸入和生成的答案都關。"),
    ("摘要檔過時", "test_C_target_5 和 test_C_random_5_s0 有 9 個 summary.json 是跑完之前寫的，題數比逐題結果少。這裡的數字都從逐題結果重算，不受影響。"),
    ("沒有收進來的", "T5、T6 的遮罩統計（results/runs/masks/*/masks.json）、T22 的偏好校正（doc/codex/bias.json）、五類 AUROC（doc/codex/five.json）、網頁示範。"),
    ("怎麼更新", "新實驗：在 adl/results_table.py 的 RULES 加一行，在 results/tables/experiments.csv 加一列，再跑 python -m adl.results_table。不要直接改 Excel，重跑會蓋掉。"),
]


def save_csv(name, rows):
    with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def save_xlsx(path, sheets):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    head, bad, good, grey = (PatternFill("solid", fgColor=c) for c in ("1F3864", "F8CBAD", "C6E0B4", "EDEDED"))
    wb = Workbook()
    wb.remove(wb.active)
    for title, (rows, freeze) in sheets.items():
        ws = wb.create_sheet(title)
        cols = list(rows[0])
        ws.append(cols)
        for r in rows:
            ws.append([r[c] for c in cols])
        for j, c in enumerate(cols, 1):
            cellh = ws.cell(1, j)
            cellh.fill, cellh.font = head, Font(bold=True, color="FFFFFF")
            cellh.alignment = Alignment(wrap_text=True, vertical="center")
            width = max(sum(2 if ord(x) > 255 else 1 for x in (f"{r[c]:.1f}" if isinstance(r[c], float) else str(r[c])))
                        for r in rows)
            width = 8 if c == "連結" else min(max(width, 8) + 2, 50)
            ws.column_dimensions[get_column_letter(j)].width = width
            points = c.startswith(("G", "自身 G")) or c in ("目標 − 隨機", "下界", "上界")
            share = c.endswith(("正確率", "無效率", "答中性", "回答率", "比例")) and c != "隨機各組正確率"
            for i, r in enumerate(rows, 2):
                x = ws.cell(i, j)
                if points and isinstance(r[c], float):
                    x.number_format = "+0.0;-0.0;0.0"
                elif share and isinstance(r[c], float):
                    x.number_format = "0.0%"
                elif "AUROC" in c and isinstance(r[c], float):
                    x.number_format = "0.000"
                elif isinstance(r[c], float) and c not in ("大小 %", "隨機 seed"):
                    x.number_format = "0.0"
                if c == "連結":
                    x.hyperlink, x.value, x.font = r[c], "開啟", Font(color="0563C1", underline="single")
                if isinstance(r[c], str):
                    x.alignment = Alignment(wrap_text=width == 50, vertical="top")
                else:
                    x.alignment = Alignment(vertical="top")
                if c.startswith("G ") and c[2:] in NAME.values() and r[c] != "":
                    if c[2:] in r["自身任務"].split("、"):
                        x.font = Font(bold=True)
                        x.fill = good if r[c] >= LIMIT else grey
                    elif c[2:] in r["超出範圍的題"].split("、"):
                        x.fill = bad
                if (c, r[c]) in (("判準", "通過"), ("範圍", "有意義的下降")):
                    x.fill = good
                elif (c, r[c]) in (("判準", "沒通過"), ("範圍", "超出範圍")):
                    x.fill = bad
                elif (c, r[c]) == ("可引用", "否"):
                    x.fill = grey
        ws.row_dimensions[1].height = 48
        ws.freeze_panes = freeze
        ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def main():
    runs = summaries()
    with ProcessPoolExecutor(max_workers=4) as pool:
        cells = list(pool.map(cell, jobs(runs), chunksize=8))
    wide, long = tables(runs, cells)
    raw, shared = run_rows(runs), shared_rows()
    with open(OUT / "experiments.csv", encoding="utf-8-sig", newline="") as f:
        index = list(csv.DictReader(f))
    lost = {r["實驗"] for r in wide + raw + shared} - {e for r in index for e in re.split("[、,]", r["編號"])}
    if lost:
        sys.exit(f"experiments.csv has no row for {sorted(lost)}")
    for name, rows in [("conditions.csv", wide), ("cells.csv", long), ("runs.csv", raw), ("text_and_shared.csv", shared)]:
        save_csv(name, rows)
    save_xlsx(OUT / "ADL_實驗總表.xlsx", {
        "總表": (wide, "D2"), "逐格明細": (long, "G2"), "原始結果": (raw, "C2"), "文字與共用神經元": (shared, "D2"),
        "實驗索引": (index, "B2"), "欄位說明": ([{"項目": a, "說明": b} for a, b in NOTES], "B2")})
    print(f"{len(wide)} conditions, {len(long)} cells, {len(raw)} runs x tasks, {len(shared)} T22-T26 rows")
    print("verdicts:", dict(Counter(r["判準"] for r in wide)))


if __name__ == "__main__":
    main()
