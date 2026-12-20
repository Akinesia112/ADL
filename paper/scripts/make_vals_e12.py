"""Values for Results, Experiments 1 and 2 (localizer ladder and the three selective lesions), \\val{e12.*}.

    python3 paper/scripts/make_vals_e12.py   ->  paper/tables/vals_e12.tex, vals_e12.prov.csv

Own-task numbers of the main lesions (accuracy, Delta, interval, largest off-target |Delta|, neutral rate)
are reused from \\val{main.*}; this script adds the localizer steps and the cross cells.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (MAIN, REPO, Vals, delta, delta_auc, find, fmt_ci, num, one, signed)  # noqa: E402

v = Vals("e12")
_add = v.add
v.add = lambda key, *a, **k: _add("e12." + key, *a, **k)  # every key is printed as \\val{e12.<key>}


def d_of(key, row, ci=False):
    d, lo, hi = delta(row)
    v.add(f"{key}", signed(d), row)
    if ci:
        v.add(f"{key}.ci", fmt_ci(lo, hi), row)
    return d


# ---- (i) Activation contrast (Welch t), zeroed at all positions, test set (T8) ---------------------
t = dict(where="all", exp="T8")
own_abs = []
for key, mask, size, own in [("t.A5", "A", "5.0", "scene"), ("t.B01", "B", "0.1", "face_emotion"),
                             ("t.B5", "B", "5.0", "face_emotion")]:
    r = one(mask=mask, size=size, task=own, **t)
    own_abs.append((abs(delta(r)[0]), r))
    d_of(f"{key}.own", r)
m, r = max(own_abs, key=lambda x: x[0])
v.add("t.ownmax", num(m), r, note="largest |own Delta| of the Scene 5%, Face 0.1% and Face 5% t-masks")
d_of("t.B5.voice", one(mask="B", size="5.0", task="voice_emotion", **t))         # Face 5% t (post hoc)
d_of("t.C5.own", one(mask="C", size="5.0", task="voice_emotion", **t), ci=True)
d_of("t.C5.age", one(mask="C", size="5.0", task="voice_age", **t), ci=True)

# ---- (ii) Per-item attribution over the whole prompt, zeroed at all positions, 1%, test set --------
a = dict(where="all", size="1.0")
d_of("attr.B.face", one(exp="T11", mask="B_attr", task="face_emotion", **a))
d_of("attr.B.voice", one(exp="T11", mask="B_attr", task="voice_emotion", **a))
d_of("attr.B.scene", one(exp="T11", mask="B_attr", task="scene", **a))
d_of("attr.A.scene", one(exp="T12", mask="A_attr", task="scene", **a))
d_of("attr.A.object", one(exp="T12", mask="A_attr", task="object", **a))

# Where the attribution sits: share of the summed attribution of the top 5% of units (ranked by the
# mask's own score) that comes from positions after the media (question, options, answer header).
for key, mask in [("share.post.A", "A_attr"), ("share.post.B", "B_attr")]:
    src = f"results/runs/masks/{mask}/masks.json"
    share = json.loads((REPO / src).read_text())["top5_share_by_position"]["post"]
    v.add(key, f"{100 * share:.0f}", None, source=src, note="top5_share_by_position.post (adl/select.py)")

# ---- (iii) Scene - object attribution contrast, all positions, 1%, test set (T13 rows) ---------------
d_of("spec.A.scene", one(exp="T13", mask="A_spec", task="scene", **a))
d_of("spec.A.sentence", one(exp="T13", mask="A_spec", task="voice_sentence", **a))
d_of("spec.A.vsex", one(exp="T13", mask="A_spec", task="voice_sex", **a))

# ---- (iv) Attribution at media tokens only, zeroed at media tokens ----------------------------------
d_of("media.A.faceage", one(exp="T15", mask="A_media", size="5.0", task="face_age"))         # test
d_of("media.B.voice", one(exp="T14", mask="B_media", size="1.0", task="voice_emotion", split="val"))
d_of("media.C.vsex", one(exp="T14", mask="C_media", size="1.0", task="voice_sex", split="val"))
for key, mask in [("media.B.nother", "B_media"), ("media.C.nother", "C_media")]:
    rows = find(exp="T14", mask=mask, size="1.0", split="val")
    v.add(key, str(len(rows) - 1), rows[0], note=f"off-target tasks measured (val), lines "
          + ";".join(str(x["_line"]) for x in rows))

# ---- Experiment 2: cross cells of the double dissociation and the Scene size ------------------------
def main_row(k, task):
    m = MAIN[k]
    return one(exp=m["exp"], mask=m["mask"], size=m["size"], task=task)


d_of("B.voice", main_row("B", "voice_emotion"), ci=True)
d_of("C.face", main_row("C", "face_emotion"), ci=True)
d_of("sweep.A2", one(exp="T27d", mask="A_media_spec", size="2.0", task="scene"))           # descriptive sweep

# Own-task AUROC change, AUROC points (x100), same rows as tab_app_full.
for k in MAIN:
    r = main_row(k, MAIN[k]["own"])
    v.add(f"{k}.dauc", signed(delta_auc(r)[0] / 100, 3), r, note="Delta AUROC on the 0-1 scale (G_AUROC / 100, sign flipped)")

v.write()
print(f"wrote {len(v.items)} values")
