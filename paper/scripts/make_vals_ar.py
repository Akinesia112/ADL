"""Values used in the results appendix (\\val{ar.*}, sections/A2_app_results.tex).

    python3 paper/scripts/make_vals_ar.py   ->  paper/tables/vals_ar.tex, vals_ar.prov.csv

Sources: results/tables/cells.csv (nine-task, sweep, threshold, all-position, RAVDESS, Daily-Omni rows),
results/tables/text_and_shared.csv (text emotion and the cross-modal candidate sets; the `目標 − 隨機`
column, already target - mean random), paper/analysis/ (offline per-emotion recall and confusion),
doc/codex/bias.json (the earlier CREMA-D -> RAVDESS bias correction, Face-5% and Voice-1%), and the mask
files under results/runs/masks/. Sign everywhere: Delta = target - mean random; negative = hurts more.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (B5, C_BASE, C_EXP, C_MASK, C_N, C_NEU_B, C_NEU_T, C_RND, C_SIZE, C_TASK, C_TGT, MAIN, PAPER,
                      REPO, TABLES, Vals, acc, delta, delta_auc, find, fmt_ci, num, one, passes_own,
                      selective, signed, within_limit)

v = Vals("ar")
_add = v.add
v.add = lambda key, *a, **k: _add("ar." + key, *a, **k)  # every key is printed as \\val{ar.<key>}

CELLS = "results/tables/cells.csv"
C5 = dict(mask="C_media_excl2", size="5.0", exp="T18", own="voice_emotion")
LES = {"A": MAIN["A"], "B": MAIN["B"], "B5": B5, "C": MAIN["C"], "C5": C5}


def add_d(key, r, nd=1):
    d, lo, hi = delta(r)
    v.add(f"{key}.d", signed(d, nd), r)
    v.add(f"{key}.ci", fmt_ci(lo, hi, nd), r)
    return d, lo, hi


def add_dauc(key, r):
    """Delta AUROC on the 0-1 scale for prose (editor ruling: the tables print x100, the text 0-1)."""
    d, lo, hi = (x / 100 for x in delta_auc(r))
    v.add(f"{key}.dauc", signed(d, 3), r, note="AUROC 0-1 scale, -G_AUROC/100")
    v.add(f"{key}.dauc.ci", fmt_ci(lo, hi, 3), r, note="AUROC 0-1 scale, flipped G_AUROC interval/100")


def comma(n):
    return f"{n:,}".replace(",", "{,}")


# ---- Tab. app-full: own-task AUROC deltas of the five columns; Voice-5% own task and voice age -------
for k, m in LES.items():
    add_dauc(f"full.{k}", one(exp=m["exp"], mask=m["mask"], size=m["size"], task=m["own"]))
add_d("full.C5", one(exp="T18", mask="C_media_excl2", size="5.0", task="voice_emotion"))
add_dauc("full.C5.age", one(exp="T18", mask="C_media_excl2", size="5.0", task="voice_age"))

# ---- Tab. app-sweep: passing ranges, computed with the paper's criterion --------------------------
SIZES = ["0.01", "0.1", "0.25", "0.5", "1.0", "2.0", "5.0", "10.0", "20.0", "50.0"]
FAM = {"A": ("A_media_spec", "scene"), "B": ("B_media_excl", "face_emotion"), "C": ("C_media_excl2", "voice_emotion")}
MAINEXP = {("A", "5.0"): "T15", ("B", "5.0"): "T16", ("C", "1.0"): "T18", ("C", "5.0"): "T18"}  # sizes not rerun in T27d
sweep_rows = {}
for fam, (mask, own) in FAM.items():
    passing = []
    for s in SIZES:
        rows = find(exp=MAINEXP.get((fam, s), "T27d"), mask=mask, size=s)
        assert len(rows) == 9, (fam, s, len(rows))
        sweep_rows[fam, s] = rows
        if selective(rows, own):
            passing.append(s)
    idx = [SIZES.index(s) for s in passing]
    assert idx == list(range(idx[0], idx[-1] + 1)), (fam, passing)  # one contiguous range
    lo, hi = (f"{float(x):g}" for x in (passing[0], passing[-1]))
    lines = sorted(r["_line"] for s in passing for r in sweep_rows[fam, s])
    v.add(f"sweep.{fam}.range", f"{lo}--{hi}", None, source=CELLS,
          note=f"sizes passing the criterion: {passing}; rows {lines[0]}..{lines[-1]} (T27d plus T15/T16/T18 for the main sizes)")
# Face at 10-50%: largest off-target |Delta| (face age) whose interval contains 0.
big = [r for s in ("10.0", "20.0", "50.0") for r in sweep_rows["B", s] if r[C_TASK] != "face_emotion"]
w = max(big, key=lambda r: abs(delta(r)[0]))
assert w[C_TASK] == "face_age" and within_limit(w) and abs(delta(w)[0]) > 5
v.add("sweep.B.faceage.max", num(abs(delta(w)[0])), w, note="largest off-target |Delta| of Face at 10-50% (face age); interval contains 0")
# Voice from 5% up: the failing off-target tasks and the largest |Delta| among them.
fails = [r for s in ("5.0", "10.0", "20.0", "50.0") for r in sweep_rows["C", s]
         if r[C_TASK] != "voice_emotion" and not within_limit(r)]
assert {r[C_TASK] for r in fails} == {"voice_age", "voice_sex"}, {r[C_TASK] for r in fails}
w = max(fails, key=lambda r: abs(delta(r)[0]))
v.add("sweep.C.failmax", num(abs(delta(w)[0])), w, note=f"largest failing off-target |Delta| of Voice at 5-50%: {w[C_TASK]} {w[C_SIZE]}%")
# Scene at 50%: the one failing off-target task.
f50 = [r for r in sweep_rows["A", "50.0"] if r[C_TASK] != "scene" and not within_limit(r)]
assert len(f50) == 1 and f50[0][C_TASK] == "voice_sex"
add_d("sweep.A50.sex", f50[0])
# Random masks: largest drop of the mean random accuracy below the intact model, over every T27d row of the sweep.
t27d = [r for k, rows in sweep_rows.items() if MAINEXP.get(k) is None for r in rows]
w = max(t27d, key=lambda r: acc(r, C_BASE) - acc(r, C_RND))
v.add("sweep.rnd.maxdrop", num(acc(w, C_BASE) - acc(w, C_RND)), w,
      note=f"max (intact acc - mean random acc) over {len(t27d)} T27d rows: {w[C_MASK]} {w[C_SIZE]}% {w[C_TASK]}")

# ---- Tab. app-threshold (T27b; 10% = T16 / T18) ----------------------------------------------------
THR = {"B": ("B_media_excl", "5.0", "T16", "face_emotion"), "C": ("C_media_excl2", "1.0", "T18", "voice_emotion")}
for k, (mask, size, exp10, own) in THR.items():
    owns = [one(exp="T27b", mask=f"{mask}_top5", size=size, task=own),
            # Voice 10%: the T27b rerun on the GPU type of the other two columns (as in tab_app_threshold)
            (one(exp="T27b", mask=mask, size=size, task=own, citable=False) if k == "C"
             else one(exp=exp10, mask=mask, size=size, task=own)),
            one(exp="T27b", mask=f"{mask}_top20", size=size, task=own)]
    ds = [delta(r)[0] for r in owns]
    v.add(f"thr.{k}.own.spread", num(max(ds) - min(ds)), None, source=CELLS,
          note=f"max - min own-task Delta over thresholds 5/10/20%, lines {[r['_line'] for r in owns]}")
add_d("thr.C5pct.age", one(exp="T27b", mask="C_media_excl2_top5", size="1.0", task="voice_age"))

# ---- Tab. app-allpos (T27a, T28) -----------------------------------------------------------------
r = one(exp="T27a", mask="B_media_excl", size="5.0", task="voice_emotion", where="all")
add_d("allpos.B5.voice", r)
v.add("allpos.B5.voice.acc", f"{acc(r):.1f}", r)
v.add("allpos.B5.voice.base", f"{acc(r, C_BASE):.1f}", r)
add_d("allpos.B5.age", one(exp="T27a", mask="B_media_excl", size="5.0", task="voice_age", where="all"))
r = one(exp="T27a", mask="C_media_excl2", size="1.0", task="voice_sex", where="all")
add_d("allpos.C.sex", r)
v.add("allpos.C.sex.acc", f"{acc(r):.1f}", r)
v.add("allpos.C.sex.rnd", f"{acc(r, C_RND):.1f}", r)
v.add("allpos.C.sex.base", f"{acc(r, C_BASE):.1f}", r)
rows = find(exp="T28", mask="B_all_excl", size="2.0", where="all")
assert len(rows) == 9 and selective(rows, "face_emotion")
r = [x for x in rows if x[C_TASK] == "face_emotion"][0]
add_d("t28.face", r)
v.add("t28.neutral.base", f"{100 * float(r[C_NEU_B]):.0f}", r, note="intact neutral-answer rate, unused test items")
v.add("t28.neutral.target", f"{100 * float(r[C_NEU_T]):.0f}", r, note="neutral-answer rate under the redesigned Face mask")
w = max((x for x in rows if x[C_TASK] != "face_emotion"), key=lambda x: abs(delta(x)[0]))
v.add("t28.maxoff", num(abs(delta(w)[0])), w, note=f"largest off-target |Delta|: {w[C_TASK]}")
MASKS = REPO / "results" / "runs" / "masks"
n2 = int(np.load(MASKS / "B_all_excl" / "target_2.npy").sum())
v.add("t28.n", comma(n2), None, source="results/runs/masks/B_all_excl/target_2.npy", note="units in the mask")
for pct in ("1", "5"):
    n = int(np.load(MASKS / "B_media_excl" / f"target_{pct}.npy").sum())
    assert n == int(np.load(MASKS / "C_media_excl2" / f"target_{pct}.npy").sum())
    v.add(f"n.r{pct}", comma(n), None, source=f"results/runs/masks/{{B_media_excl,C_media_excl2}}/target_{pct}.npy",
          note=f"units in a {pct}% mask")

# ---- Tab. app-ravdess (T20, T21) -----------------------------------------------------------------
add_d("rav.union.face", one(exp="T20", mask="BC_media", size="5+1", task="face_emotion"))
add_d("rav.union.voice", one(exp="T20", mask="BC_media", size="5+1", task="voice_emotion"))
add_d("rav.new.union.face", one(exp="T20", mask="BC_media", size="5+1", task="rav_face_emotion", bank="RAVDESS"))
add_d("rav.new.union.voice", one(exp="T20", mask="BC_media", size="5+1", task="rav_voice_emotion", bank="RAVDESS"))
r = one(exp="T20", mask="B_media_excl", size="5.0", task="rav_face_intensity", bank="RAVDESS")
add_d("rav.B5.fint", r)
v.add("rav.B5.fint.acc", f"{acc(r):.1f}", r, note="two options: chance is 50%")
add_d("rav.C.vint", one(exp="T20", mask="C_media_excl2", size="1.0", task="rav_voice_intensity", bank="RAVDESS"))
add_d("rav.av.B5", one(exp="T20", mask="B_media_excl", size="5.0", task="rav_av_emotion", bank="RAVDESS"))
add_d("rav.av.C", one(exp="T20", mask="C_media_excl2", size="1.0", task="rav_av_emotion", bank="RAVDESS"))

# ---- Tab. app-dailyomni (T27c question types) ----------------------------------------------------
types = []
for m in (MAIN["A"], MAIN["B"], B5, MAIN["C"]):
    rows = find(exp="T27c", mask=m["mask"], size=m["size"], task="daily_omni", split="all")
    assert len(rows) == 7
    types += [r for r in rows if r[C_N] != "1197"]
assert len(types) == 24
w = min(types, key=lambda r: delta(r)[0])
v.add("do.types.min", signed(delta(w)[0]), w, note="most negative Delta over the 24 type-by-lesion cells")
excl = [r for r in types if delta(r)[1] > 0 or delta(r)[2] < 0]
assert len(excl) == 1 and delta(excl[0])[0] > 0, [x["_line"] for x in excl]
add_d("do.only.excl", excl[0])  # Voice-1%, Reasoning: the only type cell whose interval excludes 0 (an improvement)

# ---- Text emotion and the candidate sets (text_and_shared.csv) -----------------------------------
TS = "results/tables/text_and_shared.csv"
with open(TABLES / "text_and_shared.csv", encoding="utf-8-sig", newline="") as fh:
    ts = [dict(r, _line=i) for i, r in enumerate(csv.DictReader(fh), start=2)]
D_, LO_, HI_ = "目標 − 隨機", "下界", "上界"


def ts_one(exp, item, mask, metric, where=None):
    rows = [r for r in ts if r["實驗"] == exp and r["題目"] == item and r["遮罩"] == mask and r["指標"] == metric
            and (where is None or r["歸零位置"] == where)]
    assert len(rows) == 1, (exp, item, mask, metric, where, len(rows))
    return rows[0]


def ts_add(key, r, ci=True):
    """AUROC rows (x100 in the file) are printed on the 0-1 scale with three decimals."""
    k, nd = (100, 3) if r["指標"] == "AUROC" else (1, 1)
    note = r["指標"] + (" (0-1 scale)" if k == 100 else "")
    v.add(f"{key}.d", signed(float(r[D_]) / k, nd), r["_line"], source=TS, note=note)
    if ci:
        v.add(f"{key}.ci", fmt_ci(float(r[LO_]) / k, float(r[HI_]) / k, nd), r["_line"], source=TS, note=note)


MELD, CPED, TREC = "英文情緒句（MELD）", "中文情緒句（CPED）", "文字分類（TREC）"
FACE, VOICE = "看臉情緒", "聽聲情緒"
quote = [r for r in ts if r["實驗"] == "T23" and r["歸零位置"] == "只關引句"]
qacc = [r for r in quote if r["指標"] == "正確率"]
assert len(qacc) == 6
w = max(qacc, key=lambda r: abs(float(r[D_])))
v.add("text.quote.acc.maxabs", num(abs(float(w[D_]))), w["_line"], source=TS,
      note=f"largest |Delta acc| with the quote zeroed (MELD, CPED, TREC x Face-5%, Voice-1%): {w['題目']} {w['遮罩']}")
qauc = [r for r in quote if r["指標"] == "AUROC" and r["題目"] in (MELD, CPED)]
assert len(qauc) == 4
w = min(qauc, key=lambda r: float(r[LO_]))
v.add("text.quote.auc.lowest", num(float(w[LO_]) / 100, 3), w["_line"], source=TS,
      note=f"(0-1 scale) lowest lower bound of Delta AUROC on MELD/CPED with the quote zeroed: {w['題目']} {w['遮罩']}")
ts_add("text.meld.C.auc", ts_one("T23", MELD, "C", "AUROC", "只關引句"))
ts_add("text.meld.C.acc", ts_one("T23", MELD, "C", "正確率", "只關引句"))
ts_add("text.meld.C.neu", ts_one("T23", MELD, "C", "答中性", "只關引句"))
ts_add("text.meld.B5.whole.auc", ts_one("T23", MELD, "B", "AUROC", "整段"))

# Candidate sets D, D1, E (T24, T25): sizes from the mask files / ranking, overlap with Face-5%.
nD1 = int(np.load(MASKS / "shared" / "D1.npy").sum())
nE = int(np.load(MASKS / "shared" / "E.npy").sum())
nD = round(530432 * 0.001)  # D = first 0.1% of the D ranking (doc/codex/ranking.tsv); D.npy is not saved
with open(REPO / "doc" / "codex" / "ranking.tsv") as fh:
    assert sum(1 for _ in fh) - 1 == nD1  # ranking lists the D1 units in rank order; D is its head
v.add("sh.n.D", comma(nD), None, source="doc/codex/ranking.tsv", note="first 0.1% of 530,432 units in the D ranking")
v.add("sh.n.D1", comma(nD1), None, source="results/runs/masks/shared/D1.npy")
v.add("sh.n.E", comma(nE), None, source="results/runs/masks/shared/E.npy")
b5 = np.load(MASKS / "B_media_excl" / "target_5.npy")
v.add("sh.D1.B5.overlap", comma(int((np.load(MASKS / "shared" / "D1.npy") & b5).sum())), None,
      source="results/runs/masks/{shared/D1,B_media_excl/target_5}.npy", note="units shared by D1 and Face-5%")
ts_add("sh.D1.meld.auc", ts_one("T24", MELD, "D1", "AUROC"))
ts_add("sh.D1.invalid", ts_one("T24", "聽聲年齡", "D1", "無效回答"))
neu = [ts_one(e, item, m, "答中性") for e, m in (("T24", "D"), ("T24", "D1"), ("T25", "E")) for item in (FACE, VOICE)]
lo_r, hi_r = min(neu, key=lambda r: float(r[D_])), max(neu, key=lambda r: float(r[D_]))
v.add("sh.neu.min", signed(float(lo_r[D_])), lo_r["_line"], source=TS, note="smallest neutral-rate rise, face/voice x D/D1/E")
v.add("sh.neu.max", signed(float(hi_r[D_])), hi_r["_line"], source=TS, note="largest neutral-rate rise, face/voice x D/D1/E")
ts_add("sh.E.face", ts_one("T25", FACE, "E", "正確率"), ci=False)
ts_add("sh.E.voice", ts_one("T25", VOICE, "E", "正確率"), ci=False)
ts_add("sh.E.meld", ts_one("T25", MELD, "E", "正確率"), ci=False)

# T26 (five options without neutral; matching tasks).
A5 = "五選一（沒有中性） "
for key, item in (("face", "看臉"), ("voice", "聽聲"), ("meld", "英文")):
    for m in ("E", "D1"):
        ts_add(f"t26.{m}.{key}", ts_one("T26", A5 + item, m, "正確率"))
for key, item in (("face", "看臉"), ("voice", "聽聲")):
    for m, name in (("B", "B5"), ("C", "C")):
        ts_add(f"t26.{name}.{key}", ts_one("T26", A5 + item, m, "正確率"))
match = [r for r in ts if r["實驗"] == "T26" and r["題目"].startswith("情緒配對") and r["遮罩"] == "E"]
assert len(match) == 4
v.add("t26.b.intact.min", num(min(float(r["原模型"]) for r in match)), None, source=TS,
      note=f"intact accuracy of the four emotion-matching groups, lines {[r['_line'] for r in match]}")
v.add("t26.b.intact.max", num(max(float(r["原模型"]) for r in match)), None, source=TS,
      note=f"intact accuracy of the four emotion-matching groups, lines {[r['_line'] for r in match]}")

# ---- Per-emotion recall and confusion (paper/analysis, offline) ----------------------------------
PE = "paper/analysis/per_emotion.csv"
with open(PAPER / "analysis" / "per_emotion.csv", encoding="utf-8", newline="") as fh:
    pe = [dict(r, _line=i) for i, r in enumerate(csv.DictReader(fh), start=2)]
NONNEU = ("ANG", "DIS", "FEA", "SAD")  # without happy and neutral
rows = [r for r in pe if r["lesion"] == "b1" and r["task"] == "face_emotion" and r["condition"] == "target" and r["emotion"] in NONNEU]
w = max(rows, key=lambda r: float(r["recall_pct"]))
v.add("pe.b1.face.other.max", num(float(w["recall_pct"])), w["_line"], source=PE,
      note="Face-1%: largest recall among anger, disgust, fear, sadness")
rows = [r for r in pe if r["lesion"] == "b5" and r["task"] == "face_emotion" and r["condition"] == "target" and r["emotion"] != "NEU"]
assert len(rows) == 5
w = max(rows, key=lambda r: float(r["recall_pct"]))
v.add("pe.b5.face.nonneu.max", num(float(w["recall_pct"])), w["_line"], source=PE,
      note="Face-5%: largest recall among the five non-neutral emotions")

CF = "paper/analysis/confusion.csv"
with open(PAPER / "analysis" / "confusion.csv", encoding="utf-8", newline="") as fh:
    cf = list(csv.DictReader(fh))
for les, task in (("b1", "face_emotion"), ("b5", "face_emotion"), ("c1", "voice_emotion")):
    for cond, name in (("target", "target"), ("random_mean", "random")):
        sel = [r for r in cf if r["lesion"] == les and r["task"] == task and r["condition"] == cond and r["true"] != "NEU"]
        tot = sum(float(r["count"]) for r in sel)
        neu = sum(float(r["count"]) for r in sel if r["answered"] == "NEU")
        assert abs(tot - 500) < 0.01, tot  # random_mean counts are stored rounded
        v.add(f"conf.{les}.nn2neu.{name}", f"{100 * neu / tot:.1f}", None, source=CF,
              note=f"{les} {task} {cond}: % of the 500 non-neutral items answered neutral")
sel = [r for r in cf if r["lesion"] == "b1" and r["task"] == "face_emotion" and r["condition"] == "target" and r["true"] == "HAP"]
miss = sum(float(r["count"]) for r in sel if r["answered"] != "HAP")
neu = sum(float(r["count"]) for r in sel if r["answered"] == "NEU")
v.add("conf.b1.hapmiss2neu", f"{100 * neu / miss:.0f}", None, source=CF, note="Face-1%: % of missed happy items answered neutral")

# ---- Earlier bias correction: offsets fitted on CREMA-D, applied to RAVDESS (doc/codex/bias.json) --
BJ = "doc/codex/bias.json"
bias = json.loads((REPO / "doc" / "codex" / "bias.json").read_text())
for key, entry in (("B5.face", "face_B"), ("C.voice", "voice_C")):
    e = bias[entry]
    for arm in ("intact", "target", "random"):
        v.add(f"bias.{key}.{arm}.raw", f"{100 * e[arm]['acc']:.1f}", f"{entry}.{arm}.acc", source=BJ)
        v.add(f"bias.{key}.{arm}.adj", f"{100 * e[arm]['adjusted']:.1f}", f"{entry}.{arm}.adjusted", source=BJ)
    v.add(f"bias.{key}.gain", signed(100 * e["target"]["gain"]), f"{entry}.target.gain", source=BJ)
    v.add(f"bias.{key}.gain.ci", fmt_ci(*(100 * x for x in e["target"]["gain_ci"])), f"{entry}.target.gain_ci", source=BJ)
    gap = 100 * (e["target"]["adjusted"] - e["random"]["adjusted"])
    v.add(f"bias.{key}.gap", signed(gap), f"{entry}.target.adjusted - {entry}.random.adjusted", source=BJ,
          note="corrected target - corrected random mean; no interval in the source")
e = bias["face_B"]["target"]
v.add("bias.B5.face.neu.raw", f"{100 * e['neutral']:.1f}", "face_B.target.neutral", source=BJ)
v.add("bias.B5.face.neu.adj", f"{100 * e['adjusted_neutral']:.1f}", "face_B.target.adjusted_neutral", source=BJ)

v.write()
print(f"wrote {len(v.items)} values")
for k, t, *_ in v.items:
    print(k, t)
