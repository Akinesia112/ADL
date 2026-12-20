"""Values for the patient comparison (appendix A3 and discussion), \\val{clin.*}.

    python3 paper/scripts/make_vals_clin.py   ->  paper/tables/vals_clin.tex, vals_clin.prov.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import B5, C_TGT, MAIN, Vals, acc, delta, fmt_ci, one, signed

v = Vals("clin")


def put(key, r):
    d, lo, hi = delta(r)
    v.add(f"clin.{key}.d", signed(d), r)
    v.add(f"clin.{key}.ci", fmt_ci(lo, hi), r)


def main_row(name, task):
    m = MAIN[name]
    return one(exp=m["exp"], mask=m["mask"], size=m["size"], task=task)


# Face-1% and Voice-1% on the two emotion tasks; Scene-5% on scene and object; Face-1% on face sex / age.
for name, tasks in [("B", ["face_emotion", "voice_emotion", "face_sex", "face_age"]),
                    ("C", ["voice_emotion", "face_emotion"]),
                    ("A", ["scene", "object"])]:
    for t in tasks:
        put(f"{name}.{t.replace('_', '.')}", main_row(name, t))
r = main_row("A", "object")
v.add("clin.A.object.acc", f"{acc(r, C_TGT):.1f}", r)

# Both lesions together (Face-5% with Voice-1%), CREMA-D test.
for t in ["face_emotion", "voice_emotion"]:
    put(f"BC.{t.replace('_', '.')}", one(exp="T20", mask="BC_media", size="5+1", task=t, bank="CREMA"))

# Audio-visual items, CREMA-D and new actors: Face-5% and Voice-1%.
for key, mask, size in [("B5", B5["mask"], B5["size"]), ("C", MAIN["C"]["mask"], MAIN["C"]["size"])]:
    put(f"av.{key}", one(exp="T21", mask=mask, size=size, task="av_emotion"))
    put(f"av.rav.{key}", one(exp="T20", mask=mask, size=size, task="rav_av_emotion", bank="RAVDESS"))
v.write()
print(f"wrote {len(v.items)} values")
