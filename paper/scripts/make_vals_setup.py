"""Item counts of the nine test tasks for the setup section (\\val{setup.n.*}).

    python3 paper/scripts/make_vals_setup.py   ->  paper/tables/vals_setup.tex, vals_setup.prov.csv

Counts are read from the nine rows of each main lesion and must agree across the three lesions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import C_N, C_UNITS, MAIN, TASKS9, Vals, one

KEY = {"scene": "scene", "object": "object", "face_emotion": "face.emotion", "voice_emotion": "voice.emotion",
       "face_sex": "face.sex", "voice_sex": "voice.sex", "voice_sentence": "sentence",
       "face_age": "face.age", "voice_age": "voice.age"}

v = Vals("setup")
for task in TASKS9:
    rows = [one(exp=m["exp"], mask=m["mask"], size=m["size"], task=task) for m in MAIN.values()]
    counts = {r[C_N] for r in rows}
    assert len(counts) == 1, (task, counts)
    v.add(f"setup.n.{KEY[task]}", rows[0][C_N], rows[0], note="test items; same in all three main lesions")
r = one(exp=MAIN["B"]["exp"], mask=MAIN["B"]["mask"], size=MAIN["B"]["size"], task="face_emotion")
v.add("setup.actors.test", r[C_UNITS], r, note="bootstrap units (actors) of the CREMA-D test tasks")
v.write()
print(f"wrote {len(v.items)} values")
