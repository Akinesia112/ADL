r"""Values for Sec. "What the lesions break" and "An evaluation pitfall" (\val{e45.*}).

    python3 paper/scripts/make_vals_e45.py   ->  paper/tables/vals_e45.tex, vals_e45.prov.csv

Only values that are not already keys in vals_main.tex or vals_b1.tex are made here.
Sources: results/tables/cells.csv (through adlpaper), results/tables/text_and_shared.csv (T23-T25 rows,
read directly; 'line' = 1-based file line), paper/analysis/{per_emotion.csv, confusion.csv}.
Sign: Delta = target - mean random (negative = worse than random). In text_and_shared.csv this is the
column '目標 − 隨機' (the 'G' column there is its negative and is not used).
Face here is Face-5% wherever RAVDESS, audio-visual or text data are used: the text-emotion and union analyses exist at Face-5% only; Face-1% on RAVDESS and audio-visual clips is in make_vals_f1.py.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (C_BASE, C_NEU_T, PAPER, REPO, Vals, acc, delta, fmt_ci, num, one,  # noqa: E402
                      signed)

v = Vals("e45")
_add = v.add
v.add = lambda key, *a, **k: _add("e45." + key, *a, **k)  # every key is printed as \val{e45.<key>}

AN = PAPER / "analysis"
TS = REPO / "results" / "tables" / "text_and_shared.csv"
SRC_TS = "results/tables/text_and_shared.csv"
SRC_REC, SRC_CONF = "paper/analysis/per_emotion.csv", "paper/analysis/confusion.csv"
OTHER4 = ["ANG", "DIS", "FEA", "SAD"]  # emotional classes other than happiness


def add_delta(key, r):
    d, lo, hi = delta(r)
    v.add(f"{key}.d", signed(d), r)
    v.add(f"{key}.ci", fmt_ci(lo, hi), r)


# ---- chance level for six options (constant, not a measurement) ----------------------------------
v.add("chance6", f"{100 / 6:.1f}", None, source="constant 100/6 (six answer options)")

# ---- per emotion, CREMA-D test (offline analysis; exploratory) ----------------------------------
with open(AN / "per_emotion.csv", encoding="utf-8") as fh:
    rec = {(r["lesion"], r["task"], r["emotion"], r["condition"]): float(r["recall_pct"]) for r in csv.DictReader(fh)}
with open(AN / "confusion.csv", encoding="utf-8") as fh:
    conf = {(r["lesion"], r["task"], r["condition"], r["true"], r["answered"]): float(r["pct_of_true"])
            for r in csv.DictReader(fh)}

# Face-1%: highest recall among anger, disgust, fear, sadness (happiness is reported from vals_b1).
m = max(rec[("b1", "face_emotion", e, "target")] for e in OTHER4)
v.add("b1.face.recall.other.max", num(m), "b1/face_emotion/{ANG,DIS,FEA,SAD}/target", SRC_REC,
      note="max recall of the four non-happy emotional classes under Face-1%")
# Face-1%: share of those items answered "neutral".
neu = [conf[("b1", "face_emotion", "target", e, "NEU")] for e in OTHER4]
v.add("b1.face.neu.other.min", f"{min(neu):.0f}", "b1/face_emotion/target/{ANG,DIS,FEA,SAD}->NEU", SRC_CONF,
      note="min over the four classes of % answered neutral")
v.add("b1.face.neu.other.max", f"{max(neu):.0f}", "b1/face_emotion/target/{ANG,DIS,FEA,SAD}->NEU", SRC_CONF,
      note="max over the four classes of % answered neutral")
# Face-5%: highest recall of any non-neutral class.
m5 = max(rec[("b5", "face_emotion", e, "target")] for e in OTHER4 + ["HAP"])
v.add("b5.face.recall.nonneu.max", num(m5), "b5/face_emotion/{ANG,DIS,FEA,HAP,SAD}/target", SRC_REC,
      note="max recall of the five non-neutral classes under Face-5%")
# Voice-1%: check that anger and fear are the two largest drops (prose names them).
dr = sorted(OTHER4 + ["HAP", "NEU"], key=lambda e: rec[("c1", "voice_emotion", e, "delta")])
assert dr[:2] == ["ANG", "FEA"], dr

# ---- expression intensity, RAVDESS (T20c; descriptive; Face-5% and Voice-1%) ---------------------
r = one(exp="T20", mask="B_media_excl", size="5.0", task="rav_face_intensity", bank="RAVDESS")
v.add("int.B5.face.base", f"{acc(r, C_BASE):.1f}", r)
v.add("int.B5.face.acc", f"{acc(r):.1f}", r)
add_delta("int.B5.face", r)
r = one(exp="T20", mask="C_media_excl2", size="1.0", task="rav_voice_intensity", bank="RAVDESS")
add_delta("int.C.voice", r)

# ---- face and voice together (T21; pre-registered; Face-5% and Voice-1%) ------------------------
# CREMA-D Delta values are main.av.B5.* and main.av.C.* in vals_main; here the neutral share and RAVDESS.
r = one(exp="T21", mask="B_media_excl", size="5.0", task="av_emotion")
v.add("av.B5.neu", f"{100 * float(r[C_NEU_T]):.1f}", r, note="CREMA-D AV, Face-5% lesion, % answered neutral")
r = one(exp="T20", mask="B_media_excl", size="5.0", task="rav_av_emotion", bank="RAVDESS")
add_delta("av.rav.B5", r)
v.add("av.rav.B5.neu", f"{100 * float(r[C_NEU_T]):.1f}", r, note="RAVDESS AV, Face-5% lesion, % answered neutral")
r = one(exp="T20", mask="C_media_excl2", size="1.0", task="rav_av_emotion", bank="RAVDESS")
add_delta("av.rav.C", r)

# ---- text_and_shared.csv (read directly) --------------------------------------------------------
with open(TS, encoding="utf-8-sig", newline="") as fh:
    ts = [dict(r, _line=i) for i, r in enumerate(csv.DictReader(fh), start=2)]
D_COL = "目標 − 隨機"

# Text emotion (T23; exploratory): Face-5% (mask B) and Voice-1% (mask C) zeroed on the quoted sentence.
text = [r for r in ts if r["實驗"] == "T23" and r["遮罩"] in ("B", "C") and r["歸零位置"] == "只關引句"
        and ("MELD" in r["題目"] or "CPED" in r["題目"])]
assert len(text) == 16, len(text)
for metric, key, scale, nd in (("AUROC", "text.dauc.max", 100, 3), ("正確率", "text.dacc.max", 1, 1)):
    rows = [r for r in text if r["指標"] == metric]
    assert len(rows) == 4
    w = max(rows, key=lambda r: abs(float(r[D_COL])))
    # The prose attributes both maxima to Voice-1% on MELD.
    assert w["遮罩"] == "C" and "MELD" in w["題目"], (metric, w["遮罩"], w["題目"])
    v.add(key, signed(float(w[D_COL]) / scale, nd), w["_line"], SRC_TS,
          note=f"largest |target - random| {metric} over Face-5%/Voice-1% x MELD/CPED, quote only: "
               f"mask {w['遮罩']}, {w['題目']}")
    lo, hi = float(w["下界"]) / scale, float(w["上界"]) / scale
    v.add(key + ".ci", fmt_ci(lo, hi, nd), w["_line"], SRC_TS)

# Cross-modal candidate sets (T24 D, D1; T25 E; exploratory): rise in "neutral" answers on faces and voices.
cand = [r for r in ts if r["實驗"] in ("T24", "T25") and r["遮罩"] in ("D", "D1", "E")
        and r["題目"] in ("看臉情緒", "聽聲情緒") and r["指標"] == "答中性"]
assert len(cand) == 6, len(cand)
lo_r = min(cand, key=lambda r: float(r[D_COL]))
hi_r = max(cand, key=lambda r: float(r[D_COL]))
v.add("shared.neu.min", num(float(lo_r[D_COL])), lo_r["_line"], SRC_TS,
      note=f"smallest rise in neutral share (target - random, points): {lo_r['遮罩']} {lo_r['題目']}")
v.add("shared.neu.max", num(float(hi_r[D_COL])), hi_r["_line"], SRC_TS,
      note=f"largest rise in neutral share (target - random, points): {hi_r['遮罩']} {hi_r['題目']}")
assert all(float(r[D_COL]) > 0 for r in cand)

v.write()
print(f"wrote {len(v.items)} values")
