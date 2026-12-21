"""Values for the Robustness subsection, Experiment 3 (\\val{e3.*}).

    python3 paper/scripts/make_vals_e3.py   ->  paper/tables/vals_e3.tex, vals_e3.prov.csv

Size sweep rows are taken exactly as fig_sweep takes them (make_fig_sweep.sweep: T27d plus T15/T16/T18
for the sizes the sweep did not rerun); passing ranges come from adlpaper.selective() over the nine rows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (B5, C_BASE, C_MASK, C_N, C_SIZE, C_NEU_T, C_RND, C_RND_EACH, C_TASK, MAIN, Vals, acc, delta, find, fmt_ci, num,
                      one, selective, signed)
from make_fig_sweep import sweep

v = Vals("e3")
_add = v.add
v.add = lambda key, *a, **k: _add("e3." + key, *a, **k)  # every key is printed as \\val{e3.<key>}


def lines(rows):
    return " ".join(str(r["_line"]) for r in rows)


def size_txt(s):
    return f"{float(s):g}"


def add_d(key, r):
    d, lo, hi = delta(r)
    v.add(f"{key}.d", signed(d), r)
    v.add(f"{key}.ci", fmt_ci(lo, hi), r)
    return d, lo, hi


def outside(r):
    d, lo, hi = delta(r)
    return abs(d) > 5 and not (lo <= 0 <= hi)


# ---- (1) size sweep: passing ranges, Face floor, Voice failures, Scene at 50%, random lesions at 50%
data = {f: sweep(f) for f in "ABC"}
for f in "ABC":
    own = MAIN[f]["own"]
    ok = [s for s, (exp, rows) in data[f].items() if selective(rows, own)]
    sizes = sorted(data[f], key=float)
    lo, hi = min(ok, key=float), max(ok, key=float)
    # the passing range must be contiguous over the tested sizes
    assert ok == [s for s in sizes if float(lo) <= float(s) <= float(hi)], (f, ok)
    allrows = [r for s in ok for r in data[f][s][1]]
    v.add(f"sweep.{f}.lo", size_txt(lo), None, note=f"smallest size passing selective() over nine rows; rows {lines(data[f][lo][1])}")
    v.add(f"sweep.{f}.hi", size_txt(hi), None, note=f"largest size passing selective() over nine rows; rows {lines(data[f][hi][1])}")

# Face from 5% on: accuracy at chance, (almost) all answers "neutral"
big = [s for s in data["B"] if float(s) >= 5]
fr = [next(r for r in data["B"][s][1] if r[C_TASK] == "face_emotion") for s in big]
v.add("sweep.B.floor.acc", f"{max(acc(r) for r in fr):.1f}", None,
      note=f"max target face-emotion accuracy over Face sizes >= 5%; lines {lines(fr)}")
v.add("sweep.B.floor.neutral", f"{min(100 * float(r[C_NEU_T]) for r in fr):.1f}", None,
      note=f"min target neutral-answer rate over Face sizes >= 5%; lines {lines(fr)}")
# Face above 5%: face age is the largest off-target change, inside the limit only by its interval
fa = [next(r for r in data["B"][s][1] if r[C_TASK] == "face_age") for s in data["B"] if float(s) > 5]
worst_fa = min(fa, key=lambda r: delta(r)[0])
assert all(not outside(r) for r in fa)
v.add("sweep.B.faceage.min", signed(delta(worst_fa)[0]), worst_fa,
      note="most negative face-age Delta of Face at sizes > 5% (interval contains 0)")

# Voice above its passing range: which off-target tasks fail
hiC = max((s for s, (e, rows) in data["C"].items() if selective(rows, "voice_emotion")), key=float)
failC = [s for s in data["C"] if float(s) > float(hiC)]
bad = [r for s in failC for r in data["C"][s][1] if r[C_TASK] != "voice_emotion" and outside(r)]
assert {r[C_TASK] for r in bad} == {"voice_age", "voice_sex"}, {r[C_TASK] for r in bad}
vs = min((r for r in bad if r[C_TASK] == "voice_sex"), key=lambda r: delta(r)[0])
v.add("sweep.C.vsex.min", signed(delta(vs)[0]), vs, note="most negative voice-sex Delta of Voice above its passing range")
v.add("sweep.C.vsex.min.size", size_txt(vs[C_SIZE]), vs)
va = min((r for r in bad if r[C_TASK] == "voice_age"), key=lambda r: delta(r)[0])
v.add("sweep.C.vage.min", signed(delta(va)[0]), va, note="most negative voice-age Delta of Voice above its passing range")
v.add("sweep.C.vage.min.size", size_txt(va[C_SIZE]), va)

# Scene at 50%: the only task outside the limit is voice sex, and the target is above random
rows50 = data["A"]["50.0"][1]
badA = [r for r in rows50 if r[C_TASK] != "scene" and outside(r)]
assert [r[C_TASK] for r in badA] == ["voice_sex"], [r[C_TASK] for r in badA]
r = badA[0]
d, lo, hi = add_d("sweep.A50.vsex", r)
assert d > 0
v.add("sweep.A50.vsex.acc", f"{acc(r):.1f}", r, note="Scene-50% target accuracy on voice sex")
v.add("sweep.A50.vsex.rnd", f"{acc(r, C_RND):.1f}", r, note="mean random accuracy on voice sex")
v.add("sweep.A50.vsex.base", f"{acc(r, C_BASE):.1f}", r, note="intact accuracy on voice sex")
r = next(x for x in rows50 if x[C_TASK] == "scene")
add_d("sweep.A50.own", r)

# Layer-matched random lesions at 50% (media tokens): largest drop of the random mean below intact
r50 = [r for f in "ABC" for r in data[f]["50.0"][1]]
assert len(r50) == 27


def rnd_drop(r):
    """Intact minus mean random accuracy in points, from item counts: cells.csv rounds both
    accuracies to four decimals, which can move the difference across a rounding boundary."""
    n = int(r[C_N])
    base = round(float(r[C_BASE]) * n)
    each = [round(float(x) / 100 * n) for x in r[C_RND_EACH].split("/")]
    assert abs(sum(each) / (3 * n) - float(r[C_RND])) < 1e-3, r["_line"]
    return 100 * (base / n - sum(each) / (3 * n))


worst = max(r50, key=rnd_drop)
v.add("rnd50.maxdrop", num(rnd_drop(worst)), worst,
      note=f"max over 3 families x 9 tasks of (intact - mean random) accuracy at 50%, from item counts: {worst[C_MASK]} {worst[C_TASK]}; lines {lines(r50)}")
# own-task Delta of Face and Voice at 50% for contrast
for f in "BC":
    r = next(x for x in data[f]["50.0"][1] if x[C_TASK] == MAIN[f]["own"])
    add_d(f"sweep.{f}50.own", r)

# ---- (2) unused test items: Voice-1%
rows = find(exp="T19", mask="C_media_excl2", size="1.0")
assert len(rows) == 9 and selective(rows, "voice_emotion")
r = next(x for x in rows if x[C_TASK] == "voice_emotion")
add_d("fresh.C", r)
others = [x for x in rows if x[C_TASK] != "voice_emotion"]
w = max(others, key=lambda x: abs(delta(x)[0]))
v.add("fresh.C.maxoff", num(abs(delta(w)[0])), w, note=f"largest |Delta| among the other eight tasks: {w[C_TASK]}")

# ---- (3) new actors (RAVDESS, five pre-registered tasks): Face-5% and Voice-1%
RAV5 = ["rav_face_emotion", "rav_voice_emotion", "rav_face_sex", "rav_voice_sex", "rav_voice_sentence"]
for key, mask, size, own in [("rav.B5", "B_media_excl", "5.0", "rav_face_emotion"),
                             ("rav.C", "C_media_excl2", "1.0", "rav_voice_emotion")]:
    rows = [one(exp="T20", mask=mask, size=size, task=t, bank="RAVDESS") for t in RAV5]
    assert selective(rows, own)
    add_d(key, next(x for x in rows if x[C_TASK] == own))
    others = [x for x in rows if x[C_TASK] != own]
    w = max(others, key=lambda x: abs(delta(x)[0]))
    v.add(f"{key}.maxoff", num(abs(delta(w)[0])), w, note=f"largest |Delta| among the other four tasks: {w[C_TASK]}")

# ---- (4) exclusion threshold 5/10/20%: Face-5% and Voice-1% (10% = T16 / T18 rows)
THR = {"B5": [("5", "T27b", "B_media_excl_top5", "5.0"), ("10", "T16", "B_media_excl", "5.0"),
              ("20", "T27b", "B_media_excl_top20", "5.0")],
       "C": [("5", "T27b", "C_media_excl2_top5", "1.0"), ("10", "T18", "C_media_excl2", "1.0"),
             ("20", "T27b", "C_media_excl2_top20", "1.0")]}
OWN = {"B5": "face_emotion", "C": "voice_emotion"}
verdict = {}
for key, specs in THR.items():
    for thr, exp, mask, size in specs:
        rows = find(exp=exp, mask=mask, size=size)
        assert len(rows) == 9, (key, thr, len(rows))
        verdict[(key, thr)] = selective(rows, OWN[key])
assert all(verdict[("B5", t)] for t in ("5", "10", "20"))
assert verdict == {**{("B5", t): True for t in ("5", "10", "20")},
                   ("C", "5"): False, ("C", "10"): True, ("C", "20"): True}, verdict
rows = find(exp="T27b", mask="C_media_excl2_top5", size="1.0")
badT = [x for x in rows if x[C_TASK] != "voice_emotion" and outside(x)]
assert [x[C_TASK] for x in badT] == ["voice_age"]
add_d("thr5.C.vage", badT[0])
own_b = [one(exp=e, mask=m, size=s, task="face_emotion") for _, e, m, s in THR["B5"]]
ds = [delta(x)[0] for x in own_b]
v.add("thr.B5.own.min", signed(min(ds)), min(own_b, key=lambda x: delta(x)[0]), note="Face-5% own Delta, most negative over thresholds")
v.add("thr.B5.own.max", signed(max(ds)), max(own_b, key=lambda x: delta(x)[0]), note="Face-5% own Delta, least negative over thresholds")

# ---- (5) zeroing at all positions: Scene-5%, Face-5%, Voice-1%; redesigned Face mask (2%)
ALLPOS = [("A", "A_media_spec", "5.0", "scene", True),
          ("B5", "B_media_excl", "5.0", "face_emotion", False),
          ("C", "C_media_excl2", "1.0", "voice_emotion", False)]
for key, mask, size, own, ok in ALLPOS:
    rows = find(exp="T27a", mask=mask, size=size, where="all")
    assert len(rows) == 9 and selective(rows, own) == ok, key
    add_d(f"allpos.{key}", next(x for x in rows if x[C_TASK] == own))
    for x in rows:
        if x[C_TASK] != own and outside(x):
            add_d(f"allpos.{key}.{x[C_TASK].replace('_', '')}", x)
r = one(exp="T27a", mask="B_media_excl", size="5.0", task="voice_emotion", where="all")
assert acc(r) > acc(r, C_BASE)
v.add("allpos.B5.voiceemotion.acc", f"{acc(r):.1f}", r, note="Face-5% all positions: target accuracy on voice emotion")
v.add("allpos.B5.voiceemotion.base", f"{acc(r, C_BASE):.1f}", r, note="intact accuracy on voice emotion")
r = one(exp="T27a", mask="C_media_excl2", size="1.0", task="voice_sex", where="all")
assert acc(r) >= acc(r, C_BASE) > acc(r, C_RND)
v.add("allpos.C.voicesex.acc", f"{acc(r):.1f}", r, note="Voice-1% all positions: target accuracy on voice sex")
v.add("allpos.C.voicesex.rnd", f"{acc(r, C_RND):.1f}", r, note="mean random accuracy on voice sex")
v.add("allpos.C.voicesex.base", f"{acc(r, C_BASE):.1f}", r, note="intact accuracy on voice sex")

rows = find(exp="T28", mask="B_all_excl", size="2.0", where="all")
assert len(rows) == 9 and selective(rows, "face_emotion")
add_d("allpos.B2", next(x for x in rows if x[C_TASK] == "face_emotion"))
others = [x for x in rows if x[C_TASK] != "face_emotion"]
w = max(others, key=lambda x: abs(delta(x)[0]))
v.add("allpos.B2.maxoff", num(abs(delta(w)[0])), w, note=f"largest |Delta| among the other eight tasks: {w[C_TASK]}")

# ---- (6) Daily-Omni: overall (n = 1197) and the six question types
overall, types = [], []
for key, m in [("A", MAIN["A"]), ("B", MAIN["B"]), ("B5", B5), ("C", MAIN["C"])]:
    rows = find(exp="T27c", mask=m["mask"], size=m["size"], task="daily_omni", split="all")
    assert len(rows) == 7, (key, len(rows))
    o = [x for x in rows if x[C_N] == "1197"]
    assert len(o) == 1
    overall += o
    types += [x for x in rows if x[C_N] != "1197"]
assert len(types) == 24
v.add("do.maxabs", num(max(abs(delta(x)[0]) for x in overall)), None,
      note=f"max |Delta| of the four overall rows (Scene-5%, Face-1%, Face-5%, Voice-1%); lines {lines(overall)}")
wt = max(types, key=lambda x: abs(delta(x)[0]))
assert all(abs(delta(x)[0]) <= 5 for x in types)
v.add("do.types.maxabs", num(abs(delta(wt)[0])), wt, note=f"max |Delta| over 3 lesions x 6 question types; lines {lines(types)}")

v.write()
print(f"wrote {len(v.items)} values")
