"""Face-1% follow-ups that arrived on 2026-12-21, \\val{f1.*}: new actors (T20b), face and voice
together (T21), and the same lesion zeroed only at the video span of audio-visual clips (T29).

    python3 paper/scripts/make_vals_f1.py   ->  paper/tables/vals_f1.tex, vals_f1.prov.csv

Status in cells.csv: the T20/T21 Face-1% rows are 看過結果才加 (post hoc: added after the size was
chosen from the sweep). T29's criterion was written down before any of its results (docs/test-plan.md,
"T29"), its design came after the Face-5% audio-visual result; the RAVDESS repeat is descriptive.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (C_TASK, MAIN, REPO, Vals, acc, cells, delta, find, fmt_ci, num, one, passes_own,
                      selective, signed, within_limit)

v = Vals("f1")
B = MAIN["B"]["mask"]
assert MAIN["B"]["size"] == "1.0"


def add_d(key, r, **kw):
    d, lo, hi = delta(r)
    v.add(f"f1.{key}.d", signed(d), r, **kw)
    v.add(f"f1.{key}.ci", fmt_ci(lo, hi), r, **kw)


# ---- new actors (RAVDESS): the five tasks available there -------------------------------------------
RAV5 = ["rav_face_emotion", "rav_voice_emotion", "rav_face_sex", "rav_voice_sex", "rav_voice_sentence"]
rav = {r[C_TASK]: r for r in find(exp="T20", mask=B, size="1.0", bank="RAVDESS")}
five = [rav[k] for k in RAV5]
assert selective(five, "rav_face_emotion"), "Face-1% should meet the criterion on the five RAVDESS tasks"
add_d("rav", rav["rav_face_emotion"])
add_d("rav.voice", rav["rav_voice_emotion"])
others = [r for r in five if r[C_TASK] != "rav_face_emotion"]
w = max(others, key=lambda r: abs(delta(r)[0]))
v.add("f1.rav.maxoff", num(abs(delta(w)[0])), w, note=f"largest |Delta| among the other four tasks: {w[C_TASK]}")
# expression intensity (descriptive, two options)
add_d("rav.fint", rav["rav_face_intensity"])
v.add("f1.rav.fint.acc", f"{acc(rav['rav_face_intensity']):.1f}", rav["rav_face_intensity"],
      note="two options: chance is 50%")

# ---- face and voice together, both spans zeroed (as T21) -------------------------------------------
av = one(exp="T21", mask=B, size="1.0", task="av_emotion")
av_rav = rav["rav_av_emotion"]
add_d("av", av)
add_d("av.rav", av_rav)

# ---- T29: zeroed only at the video span --------------------------------------------------------------
VIDEO = "只關影片 token"
t29 = [r for r in cells() if r["實驗"] == "T29" and r["遮罩"] == B and r["大小 %"] == "1.0"
       and r["歸零位置"] == VIDEO and r["可引用"] == "是"]
vid = {r[C_TASK]: r for r in t29}
assert sorted(vid) == ["av_emotion", "rav_av_emotion"], sorted(vid)
add_d("vid", vid["av_emotion"])
add_d("vid.rav", vid["rav_av_emotion"])
assert passes_own(vid["av_emotion"])  # criterion 1, first half: drop of at least 5 with interval below 0

# Paired difference (both spans minus video span only), from the committed T29 report. The report
# prints G (positive = worse); the paper prints Delta = -G, so the difference and its interval flip.
REPORT = REPO / "results" / "runs" / "t29_report.txt"
text = REPORT.read_text(encoding="utf-8").splitlines()
pat = re.compile(r"Delta = G_m - G_v\s+([+-]?[\d.]+)\s*\[\s*([+-]?[\d.]+),\s*([+-]?[\d.]+)\]")
gpat = re.compile(r"G_([mv]) \(.*?\)\s+([+-]?[\d.]+)")
block, found = None, {}
for i, line in enumerate(text, start=1):
    if line.startswith("== "):
        block = "cremad" if "CREMA-D" in line else "ravdess"
        found[block] = {}
    m = gpat.search(line)
    if m:
        found[block]["G" + m.group(1)] = float(m.group(2))
    m = pat.search(line)
    if m:
        found[block]["diff"] = (float(m.group(1)), float(m.group(2)), float(m.group(3)), i)
# the report's G values must be the ones in cells.csv
for blk, rm, rv in (("cremad", av, vid["av_emotion"]), ("ravdess", av_rav, vid["rav_av_emotion"])):
    assert abs(found[blk]["Gm"] + delta(rm)[0]) < 0.06, (blk, found[blk], delta(rm))
    assert abs(found[blk]["Gv"] + delta(rv)[0]) < 0.06, (blk, found[blk], delta(rv))
for blk, key in (("cremad", "vid.diff"), ("ravdess", "vid.rav.diff")):
    g, glo, ghi, line = found[blk]["diff"]
    v.add(f"f1.{key}.d", signed(-g), line, source="results/runs/t29_report.txt",
          note="Delta(both spans) - Delta(video span only), paired actor bootstrap; sign flipped from the report's G")
    v.add(f"f1.{key}.ci", fmt_ci(-ghi, -glo), line, source="results/runs/t29_report.txt")
g, glo, ghi, _ = found["cremad"]["diff"]
assert glo <= 0 <= ghi, "criterion 1 of T29: the difference interval contains 0"
v.write()
for it in v.items:
    print(it[0], it[1])
