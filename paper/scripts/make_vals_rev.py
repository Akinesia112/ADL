"""Values added in revision, \\val{rev.*}: a stricter off-target rule, the spread of the three random
lesions, and the exclusion-threshold rerun on one GPU type.

    python3 paper/scripts/make_vals_rev.py   ->  paper/tables/vals_rev.tex, vals_rev.prov.csv
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (B5, C_TASK, MAIN, REPO, TASK_LABEL, TASKS9, Vals, delta, delta_auc, find, fmt_ci, num, one,
                      passes_own, selective, signed)
from make_fig_sweep import sweep

v = Vals("rev")


def nine(exp, mask, size):
    rows = find(exp=exp, mask=mask, size=size)
    assert sorted(r[C_TASK] for r in rows) == sorted(TASKS9), (exp, mask, size)
    return rows


def inside5(r):
    """Stricter off-target rule (equivalence): the whole 95% interval lies within +-5 points."""
    d, lo, hi = delta(r)
    return lo >= -5 and hi <= 5


def strict(rows, own):
    return all(passes_own(r) if r[C_TASK] == own else inside5(r) for r in rows)


def strict_fails(rows, own):
    return [r for r in rows if r[C_TASK] != own and not inside5(r)]


LES = {"A": (MAIN["A"], "5.0"), "B": (MAIN["B"], "1.0"), "C": (MAIN["C"], "1.0"),
       "B5": (dict(B5, own="face_emotion"), "5.0")}
EXP = {"A": "T15", "B": "T27d", "C": "T18", "B5": "T16"}
fails = {}
for k, (m, size) in LES.items():
    rows = nine(EXP[k], m["mask"], size)
    own = MAIN[k[0]]["own"]
    assert selective(rows, own)
    fails[k] = strict_fails(rows, own)
# What the prose says: Scene-5% and Face-1% also meet the stricter rule; Voice-1% misses it on voice
# age only, Face-5% on face age only.
assert not fails["A"] and not fails["B"], fails
assert [r[C_TASK] for r in fails["C"]] == ["voice_age"], [r[C_TASK] for r in fails["C"]]
assert [r[C_TASK] for r in fails["B5"]] == ["face_age"], [r[C_TASK] for r in fails["B5"]]
for k, key in (("C", "C.vage"), ("B5", "B5.fage")):
    r = fails[k][0]
    d, lo, hi = delta(r)
    v.add(f"rev.strict.{key}.d", signed(d), r)
    v.add(f"rev.strict.{key}.ci", fmt_ci(lo, hi), r)

# Sizes of the sweep at which each family meets the stricter rule.
for fam in "ABC":
    own = MAIN[fam]["own"]
    ok = [s for s, (exp, rows) in sweep(fam).items() if strict(rows, own)]
    txt = ", ".join(f"{float(s):g}" for s in sorted(ok, key=float)) if ok else "none"
    v.add(f"rev.strict.sizes.{fam}", txt, None, note="sizes (%) meeting the stricter rule; rows as in fig_sweep")
    allsizes = sorted(sweep(fam), key=float)
    idx = [allsizes.index(s) for s in sorted(ok, key=float)]
    assert idx == list(range(idx[0], idx[-1] + 1)), (fam, ok)  # a contiguous range
    lo_, hi_ = (f"{float(allsizes[i]):g}" for i in (idx[0], idx[-1]))
    v.add(f"rev.strict.range.{fam}", lo_ if lo_ == hi_ else f"{lo_}--{hi_}", None,
          note="range of sizes (%) meeting the stricter rule")

# Spread of the three random lesions on the own task (runs.csv, one row per run and task).
RUNS = REPO / "results" / "tables" / "runs.csv"
with open(RUNS, encoding="utf-8-sig", newline="") as fh:
    runs = [dict(r, _line=i) for i, r in enumerate(csv.DictReader(fh), start=2)]
for k, (m, size) in LES.items():
    own = MAIN[k[0]]["own"]
    rr = [r for r in runs if r["實驗"] == EXP[k] and r["遮罩"] == m["mask"] and r["大小 %"] == size
          and r["任務代號"] == own and r["種類"] == "隨機遮罩" and r["切分"] == "測試集"
          and r["歸零位置"] == "媒體 token" and r["可引用"] == "是"]
    assert len(rr) == 3, (k, len(rr))
    a = sorted(100 * float(r["正確率"]) for r in rr)
    v.add(f"rev.rnd.{k}.min", num(a[0]), rr[0]["_line"], source="results/tables/runs.csv")
    v.add(f"rev.rnd.{k}.max", num(a[-1]), rr[-1]["_line"], source="results/tables/runs.csv")

# Largest drop of a single random lesion below the intact model over the size sweep (the mean of the
# three is \val{ar.sweep.rnd.maxdrop}).
INTACT = {r[C_TASK]: 100 * float(r["原模型正確率"]) for r in find(exp="T27d", mask=MAIN["B"]["mask"], size="1.0")}
single = [r for r in runs if r["實驗"] == "T27d" and r["種類"] == "隨機遮罩" and r["切分"] == "測試集"
          and r["可引用"] == "是" and r["任務代號"] in INTACT]
w = max(single, key=lambda r: INTACT[r["任務代號"]] - 100 * float(r["正確率"]))
v.add("rev.rnd.single.maxdrop", num(INTACT[w["任務代號"]] - 100 * float(w["正確率"])), w["_line"],
      source="results/tables/runs.csv",
      note=f"largest (intact - single random lesion) over {len(single)} T27d random runs x tasks: "
           f"{w['遮罩']} {w['大小 %']}% seed {w['隨機 seed']} {w['任務代號']}")
print("single", len(single), w["遮罩"], w["大小 %"], w["任務代號"])

# Exclusion-threshold check, Voice-1% at the default 10%: rerun of target and random masks on RTX 3090
# (rows marked not citable in cells.csv because they duplicate the main run on another GPU type).
for task, key in (("voice_emotion", "own"), ("voice_age", "vage")):
    r = one(exp="T27b", mask=MAIN["C"]["mask"], size="1.0", task=task, citable=False)
    d, lo, hi = delta(r)
    v.add(f"rev.thr10.C.{key}.d", signed(d), r, note="RTX 3090 rerun, exclusion 10%")
    v.add(f"rev.thr10.C.{key}.ci", fmt_ci(lo, hi), r, note="RTX 3090 rerun, exclusion 10%")
# Face-1% AUROC interval from cells.csv, so the main text and tab_app_full print the same interval
# (the offline analysis uses another bootstrap stream and differs by up to 0.002).
r = one(exp="T27d", mask=MAIN["B"]["mask"], size="1.0", task="face_emotion")
d, lo, hi = delta_auc(r)
v.add("rev.B.dauc", signed(d / 100, 3), r, note="Face-1% Delta AUROC on facial emotion, 0-1 scale")
v.add("rev.B.dauc.ci", fmt_ci(lo / 100, hi / 100, 3), r, note="its 95% interval, 0-1 scale")
v.write()
for it in v.items:
    print(it[0], it[1])
