"""Lesions as a probe of audio-visual fusion, \\val{fus.*}: emotion accuracy from the face only, the voice
only and both together (audio-visual), for the intact model, Face-1% and Voice-1%, on the CREMA-D test
set (cd) and RAVDESS unseen actors (rav); the "neutral" share on the audio-visual task; and a clip-matched
comparison of Face-1% on the voice-only and the audio-visual items.

    python3 paper/scripts/make_vals_fusion.py   ->  paper/tables/vals_fusion.tex, vals_fusion.prov.csv

Accuracies use the same cells.csv rows as Fig. fig_av (make_fig_av.rows_for); if figures/fig_av.prov.csv
exists, every value is checked against it. The clip-matched numbers are computed from the saved
predictions results/runs/<run>/<task>.test.jsonl, where <run> is the 目標遮罩資料夾 of the cells.csv row
(intact runs: baseline/ for CREMA-D voice, t21_test_baseline/ for CREMA-D audio-visual, t20_rav_baseline/
for RAVDESS). A clip is identified by its manifest id (field "id"): CREMA-D "cremad/<actor>_<sentence>_
<emotion>_<level>" names one recording whose .wav is the voice-only input and whose .flv (video + audio)
is the audio-visual input; RAVDESS "ravdess/<emotion>-<level>-<statement>-<repetition>-<actor>" names one
take whose audio-only file is the voice-only input and whose cropped video-only file plus that audio is
the audio-visual input. The voice-only and audio-visual item sets were sampled separately, so they share
only part of their clips.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import C_BASE, C_NEU_B, C_NEU_T, C_RND, C_TGT, OUT_FIGS, REPO, Vals  # noqa: E402
from make_fig_av import CONDS, DATASETS, TASK, VIDEO_LABEL, rows_for  # noqa: E402

v = Vals("fusion")
DS = {"cremad": "cd", "ravdess": "rav"}
FAM = {"Face-1% lesion": "B", "Voice-1% lesion": "C", VIDEO_LABEL: "Bv"}
RUNS = REPO / "results" / "runs"
CELLS = "results/tables/cells.csv"
INTACT_RUN = {("cremad", "voice"): "baseline", ("cremad", "av"): "t21_test_baseline",
              ("ravdess", "voice"): "t20_rav_baseline", ("ravdess", "av"): "t20_rav_baseline"}


def pct(x):
    return f"{100 * float(x):.1f}"


# ---- the figure's provenance, to check that text and figure agree ---------------------------------------
fig_prov = {}
prov_file = OUT_FIGS / "fig_av.prov.csv"
if prov_file.exists():
    with open(prov_file, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            fig_prov[(r["dataset"], r["condition"], r["series"])] = float(r["value"])


def check(ds, cond, series, value):
    if fig_prov:
        assert abs(fig_prov[(ds, cond, series)] - value) < 1e-3, (ds, cond, series, value)


# ---- 1-2. accuracies and the neutral share ------------------------------------------------------------
for ds, _ in DATASETS:
    d = DS[ds]
    for cond, _ in CONDS:
        series = rows_for(ds, cond)
        r0 = series[0][2]
        v.add(f"fus.{d}.intact.{cond}", pct(r0[C_BASE]), r0, CELLS, note=f"intact accuracy %, {TASK[ds][cond]}")
        check(ds, cond, "intact", 100 * float(r0[C_BASE]))
        for lab, fam, r, exp in series:
            key = FAM[lab]
            assert r[C_BASE] == r0[C_BASE]
            v.add(f"fus.{d}.{key}.{cond}.acc", pct(r[C_TGT]), r, CELLS, note=f"{lab}: accuracy %, {TASK[ds][cond]} ({exp})")
            v.add(f"fus.{d}.{key}.{cond}.rnd", pct(r[C_RND]), r, CELLS,
                  note=f"{lab}: mean accuracy % of its three layer-matched random masks ({exp})")
            check(ds, cond, f"{lab}: lesion", 100 * float(r[C_TGT]))
            check(ds, cond, f"{lab}: random mean", 100 * float(r[C_RND]))
            if cond == "av" and key in ("B", "Bv"):
                v.add(f"fus.{d}.{key}.av.neu", pct(r[C_NEU_T]), r, CELLS,
                      note=f"{lab}: share of 'neutral' answers %, audio-visual emotion ({exp})")
        if cond == "av":
            v.add(f"fus.{d}.intact.av.neu", pct(r0[C_NEU_B]), r0, CELLS,
                  note="intact model: share of 'neutral' answers %, audio-visual emotion")


# ---- 3. clip-matched comparison: Face-1% on voice-only vs audio-visual items ----------------------------
def load(run, task):
    path = RUNS / run / f"{task}.test.jsonl"
    with open(path, encoding="utf-8") as fh:
        items = {j["id"]: j for j in map(json.loads, fh)}
    return items, str(path.relative_to(REPO))


def acc_on(items, ids):
    return 100 * sum(items[i]["pred"] == items[i]["label"] for i in ids) / len(ids)


EXPECT = {"cd": (215, 26.5, 44.7), "rav": (342, 44.4, 51.2)}   # found by an earlier review
for ds, _ in DATASETS:
    d = DS[ds]
    rows = {cond: next(r for lab, _, r, _ in rows_for(ds, cond) if FAM[lab] == "B") for cond in ("voice", "av")}
    pred, src = {}, {}
    for cond, r in rows.items():
        pred[cond], src[cond] = load(r["目標遮罩資料夾"], TASK[ds][cond])
        assert len(pred[cond]) == int(r["題數"]), (ds, cond)
        # the saved predictions reproduce the accuracy in cells.csv
        assert abs(acc_on(pred[cond], list(pred[cond])) - 100 * float(r[C_TGT])) < 0.01, (ds, cond)
    shared = sorted(set(pred["voice"]) & set(pred["av"]))
    n, a_av, a_vo = len(shared), acc_on(pred["av"], shared), acc_on(pred["voice"], shared)
    assert (n, round(a_av, 1), round(a_vo, 1)) == EXPECT[d], (d, n, a_av, a_vo)
    both = f"{src['voice']} & {src['av']}"
    how = "clips present in both the voice-only and the audio-visual item set, matched by manifest id"
    v.add(f"fus.{d}.shared.n", f"{n}", source=both, note=how)
    v.add(f"fus.{d}.B.shared.av", f"{a_av:.1f}", source=src["av"], note=f"Face-1% accuracy % on the {n} shared clips, audio-visual")
    v.add(f"fus.{d}.B.shared.voice", f"{a_vo:.1f}", source=src["voice"], note=f"Face-1% accuracy % on the {n} shared clips, voice only")
    for cond in ("voice", "av"):
        base, bsrc = load(INTACT_RUN[(ds, cond)], TASK[ds][cond])
        assert abs(acc_on(base, list(base)) - 100 * float(rows[cond][C_BASE])) < 0.01, (ds, cond)
        v.add(f"fus.{d}.intact.shared.{cond}", f"{acc_on(base, shared):.1f}", source=bsrc,
              note=f"intact accuracy % on the same {n} shared clips, {TASK[ds][cond]}")

v.write()
for it in v.items:
    print(it[0], it[1])
