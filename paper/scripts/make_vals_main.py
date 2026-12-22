"""Values used in the abstract, introduction, discussion and conclusion (\\val{main.*}).

    python3 paper/scripts/make_vals_main.py   ->  paper/tables/vals_main.tex, vals_main.prov.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (B5, C_BASE, C_NEU_B, C_NEU_R, C_NEU_T, C_TASK, MAIN, Vals, acc, delta, find,
                      fmt_ci, num, one, signed)

v = Vals("main")
_add = v.add
v.add = lambda key, *a, **k: _add("main." + key, *a, **k)  # every key is printed as \\val{main.<key>}


def own_row(m):
    return one(exp=m["exp"], mask=m["mask"], size=m["size"], task=m["own"])


def add_lesion(key, m):
    rows = find(exp=m["exp"], mask=m["mask"], size=m["size"])
    assert len(rows) == 9, (key, len(rows))
    r = own_row(m)
    d, lo, hi = delta(r)
    v.add(f"{key}.d", signed(d), r)
    v.add(f"{key}.ci", fmt_ci(lo, hi), r)
    if key in MAIN:  # magnitude for prose ("lowers face emotion by 16.2 points")
        assert d < 0, (key, d)
        v.add(f"{key}.dabs", num(abs(d)), r, note="own-task Delta without sign")
    v.add(f"{key}.base", f"{acc(r, C_BASE):.1f}", r)
    v.add(f"{key}.acc", f"{acc(r):.1f}", r)
    others = [x for x in rows if x[C_TASK] != m["own"]]
    worst = max(others, key=lambda x: abs(delta(x)[0]))
    v.add(f"{key}.maxoff", num(abs(delta(worst)[0])), worst, note=f"largest |Delta| among the other eight tasks: {worst[C_TASK]}")


for k, m in MAIN.items():
    add_lesion(k, m)
add_lesion("B5", B5)
_worst = max(float(dict((k, t) for k, t, *_ in v.items)[f"main.{k}.maxoff"]) for k in MAIN)
v.add("maxoff.main", f"{_worst:.1f}", None, note="max of A.maxoff, B.maxoff, C.maxoff above")

# Neutral-answer rates on the CREMA-D test set (intact model, Face-1%, Face-5%).
r = own_row(MAIN["B"])
v.add("neutral.intact.face", f"{100 * float(r[C_NEU_B]):.0f}", r)
v.add("B.neutral", f"{100 * float(r[C_NEU_T]):.1f}", r)
r5 = own_row(B5)
v.add("B5.neutral", f"{100 * float(r5[C_NEU_T]):.1f}", r5)
rc = own_row(MAIN["C"])
v.add("neutral.intact.voice", f"{100 * float(rc[C_NEU_B]):.0f}", rc)
v.add("C.neutral", f"{100 * float(rc[C_NEU_T]):.1f}", rc)

# Total neurons and mask sizes (constants of the model; counts checked against masks.json by the method agent).
v.add("n.total", "530{,}432", None, source="28 layers x 18,944 gate units (adl/omni.py)")

# Voice on unused items and the failed pre-registered 5%.
r = one(exp="T19", mask="C_media_excl2", size="1.0", task="voice_emotion")
d, lo, hi = delta(r)
v.add("C.fresh.d", signed(d), r)
v.add("C.fresh.ci", fmt_ci(lo, hi), r)
r = one(exp="T18", mask="C_media_excl2", size="5.0", task="voice_age")
d, lo, hi = delta(r)
v.add("C5.age.d", signed(d), r)
v.add("C5.age.ci", fmt_ci(lo, hi), r)

# New actors (RAVDESS): only Face-5% and Voice-1% exist.
for key, mask, size, task in [("rav.B5", "B_media_excl", "5.0", "rav_face_emotion"),
                              ("rav.C", "C_media_excl2", "1.0", "rav_voice_emotion")]:
    r = one(exp="T20", mask=mask, size=size, task=task, bank="RAVDESS")
    d, lo, hi = delta(r)
    v.add(f"{key}.d", signed(d), r)
    v.add(f"{key}.ci", fmt_ci(lo, hi), r)

# Daily-Omni overall (n = 1197): the three pre-registered lesions (Face-5%) and Face-1%, added post hoc.
worst = 0
for key, m in [("A", MAIN["A"]), ("B", MAIN["B"]), ("B5", B5), ("C", MAIN["C"])]:
    r = one(exp="T27c", mask=m["mask"], size=m["size"], task="daily_omni", split="all", n=1197)
    d, lo, hi = delta(r)
    v.add(f"do.{key}.d", signed(d), r)
    v.add(f"do.{key}.ci", fmt_ci(lo, hi), r)
    worst = max(worst, abs(d))
v.add("do.maxabs", num(worst), None, note="max |Delta| of the four overall Daily-Omni rows above")

# Audio-visual (CREMA-D, T21): Face-5% and Voice-1%.
for key, mask, size in [("av.B5", "B_media_excl", "5.0"), ("av.C", "C_media_excl2", "1.0")]:
    r = one(exp="T21", mask=mask, size=size, task="av_emotion")
    d, lo, hi = delta(r)
    v.add(f"{key}.d", signed(d), r)
    v.add(f"{key}.ci", fmt_ci(lo, hi), r)

# All positions (T27a): Scene still passes.
r = one(exp="T27a", mask="A_media_spec", size="5.0", task="scene", where="all")
d, lo, hi = delta(r)
v.add("allpos.A.d", signed(d), r)
v.add("allpos.A.ci", fmt_ci(lo, hi), r)

v.write()
print(f"wrote {len(v.items)} values")
