"""Figure: what breaks when face and voice are given together. Emotion accuracy with the face only, the
voice only, and both (audio-visual), for the intact model, the Face-1% lesion and the Voice-1% lesion, each
with the mean of its three layer-matched random masks. In the audio-visual group one more bar: Face-1%
zeroed at the video tokens only (audio tokens intact). CREMA-D test set and RAVDESS (24 unseen actors).
Body figure, one column wide. Face-5% runs are in tab_app_ravdess.
Rows of cells.csv (media tokens; in the audio-visual task the mask is zeroed at both the video and the
audio tokens): CREMA-D unimodal T27d (Face-1%) / T18 (Voice-1%), audio-visual T21; RAVDESS T20 (rav_*);
video tokens only T29 (歸零位置 = 只關影片 token). make_vals_fusion.py prints the same rows as text.
Output: figures/fig_av.pdf + .prov.csv.
    python3 paper/scripts/make_fig_av.py      (or from paper/: python3 scripts/make_fig_av.py)
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (C_BASE, C_CITE, C_EXP, C_MASK, C_RND, C_SIZE, C_TASK, C_TGT, C_WHERE, COL_W, MAIN,
                      OUT_FIGS, STYLE, cells, one, setup_mpl)

NAME = "fig_av"
N_OPTIONS = 6   # six emotion options on both datasets (adl/tasks.py EMOTIONS, adl/manifest.py RAV_EMOTIONS)
LESIONS = [  # (label, family, mask, size, {dataset: {condition: experiment}})
    # Face-1%: nine-task rows from the size sweep (T27d); audio-visual T21, RAVDESS T20
    ("Face-1% lesion", "B", MAIN["B"]["mask"], MAIN["B"]["size"],
     {"cremad": {"face": "T27d", "voice": "T27d", "av": "T21"}, "ravdess": {c: "T20" for c in ("face", "voice", "av")}}),
    ("Voice-1% lesion", "C", MAIN["C"]["mask"], MAIN["C"]["size"],
     {"cremad": {"face": "T18", "voice": "T18", "av": "T21"}, "ravdess": {c: "T20" for c in ("face", "voice", "av")}}),
]
TASK = {"cremad": {"face": "face_emotion", "voice": "voice_emotion", "av": "av_emotion"},
        "ravdess": {"face": "rav_face_emotion", "voice": "rav_voice_emotion", "av": "rav_av_emotion"}}
DATASETS = [("cremad", "CREMA-D (test set)"), ("ravdess", "RAVDESS (unseen actors)")]
CONDS = [("face", "Face"), ("voice", "Voice"), ("av", "Face +\nvoice")]
HATCH = {"B": "////", "C": "....", "Bv": "\\\\\\\\"}
VIDEO = "只關影片 token"   # 歸零位置 of the T29 rows: Face-1% zeroed at the video span only
VIDEO_LABEL = "Face-1%, video tokens only"
FACE_LIGHT = "#F2BE99"     # STYLE["B"] colour blended 50% with white


def video_only(ds):
    """The T29 row: Face-1% zeroed only at the video tokens of the audio-visual clip."""
    rr = [r for r in cells() if r[C_EXP] == "T29" and r[C_MASK] == MAIN["B"]["mask"]
          and r[C_SIZE] == MAIN["B"]["size"] and r[C_WHERE] == VIDEO and r[C_TASK] == TASK[ds]["av"]
          and r[C_CITE] == "是"]
    assert len(rr) == 1, (ds, len(rr))
    return rr[0]


def rows_for(ds, cond):
    """[(series label, family key, cells.csv row, experiment)] in bar order (after the intact bar)."""
    out = [(lab, fam, one(exp=exps[ds][cond], mask=mask, size=size, task=TASK[ds][cond]), exps[ds][cond])
           for lab, fam, mask, size, exps in LESIONS]
    if cond == "av":   # the video-only bar sits next to the Face-1% bar
        out.insert(1, (VIDEO_LABEL, "Bv", video_only(ds), "T29"))
    return out


def main():
    plt = setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact final size; axes are placed in inches
    plt.rcParams["hatch.linewidth"] = 0.5
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    W, H = COL_W, 1.65
    fig = plt.figure(figsize=(W, H))
    L, R, B, T, gap = 0.40, 0.02, 0.24, 0.40, 0.08
    pw = (W - L - R - gap) / 2
    axes = [fig.add_axes([(L + k * (pw + gap)) / W, B / H, pw / W, (H - B - T) / H]) for k in range(2)]
    prov = []
    bw = 0.21
    for a, (ds, title) in zip(axes, DATASETS):
        for i, (cond, _) in enumerate(CONDS):
            series = rows_for(ds, cond)
            nb = len(series) + 1                       # bars in this group, intact first
            x0 = i - (nb - 1) * bw / 2                 # centre the group on its tick
            base = None
            for j, (lab, fam, r, exp) in enumerate(series):
                b0, rnd, tgt = (100 * float(r[c]) for c in (C_BASE, C_RND, C_TGT))
                assert base is None or abs(base - b0) < 1e-9, "intact accuracy differs between rows"
                base = b0
                x = x0 + (j + 1) * bw
                color = FACE_LIGHT if fam == "Bv" else STYLE[fam]["color"]
                a.bar(x, tgt, bw, color=color, edgecolor="black", lw=0.5, hatch=HATCH[fam], zorder=2)
                a.plot([x - bw * 0.32, x + bw * 0.32], [rnd, rnd], color="0.2", lw=1.3, zorder=3,
                       solid_capstyle="butt")
                for q, v in (("random mean", rnd), ("lesion", tgt)):
                    prov.append(dict(figure=NAME, dataset=ds, condition=cond, series=f"{lab}: {q}",
                                     task=TASK[ds][cond], value=f"{v:.4f}", experiment=exp,
                                     source="results/tables/cells.csv", line=r["_line"]))
                if j == 0:
                    prov.append(dict(figure=NAME, dataset=ds, condition=cond, series="intact",
                                     task=TASK[ds][cond], value=f"{base:.4f}", experiment=exp,
                                     source="results/tables/cells.csv", line=r["_line"]))
            a.bar(x0, base, bw, color="white", edgecolor="black", lw=0.6, zorder=2)
        a.axhline(100 / N_OPTIONS, color="0.35", lw=0.6, ls=(0, (1.5, 1.5)), zorder=4)
        a.set_xticks(range(len(CONDS)), [c for _, c in CONDS])
        a.tick_params(axis="x", length=0, pad=2)
        a.set_xlim(-0.5, len(CONDS) - 0.5)
        a.set_ylim(0, 70)
        a.set_title(title, fontsize=7, pad=2)
        for lab in a.get_xticklabels():
            lab.set_linespacing(0.9)
    axes[0].set_ylabel("Emotion accuracy (%)", labelpad=1, fontsize=7)
    axes[1].set_yticklabels([])
    axes[0].set_yticks([0, 100 / N_OPTIONS, 40, 60], ["0", f"{100 / N_OPTIONS:.1f}", "40", "60"])
    axes[1].set_yticks([0, 100 / N_OPTIONS, 40, 60])

    handles = [Patch(facecolor="white", edgecolor="black", lw=0.6, label="Intact"),
               Patch(facecolor=STYLE["B"]["color"], edgecolor="black", lw=0.5, hatch=HATCH["B"],
                     label=LESIONS[0][0]),
               Patch(facecolor=FACE_LIGHT, edgecolor="black", lw=0.5, hatch=HATCH["Bv"], label=VIDEO_LABEL),
               Patch(facecolor=STYLE["C"]["color"], edgecolor="black", lw=0.5, hatch=HATCH["C"],
                     label="Voice-1% lesion"),
               Line2D([], [], color="0.2", lw=1.3, label="Random-mask mean")]
    # legends fill column by column: row 1 = Intact, Face-1%, video only; row 2 = Voice-1%, random mean
    order = [0, 3, 1, 4, 2]
    fig.legend(handles=[handles[k] for k in order], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               fontsize=7, handlelength=1.3, columnspacing=0.7, handletextpad=0.3, borderaxespad=0.05,
               labelspacing=0.2)

    OUT_FIGS.mkdir(exist_ok=True)
    fig.savefig(OUT_FIGS / f"{NAME}.pdf")
    with open(OUT_FIGS / f"{NAME}.prov.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0]))
        w.writeheader()
        w.writerows(prov)
    print(f"wrote {OUT_FIGS / NAME}.pdf ({len(prov)} prov rows)")


if __name__ == "__main__":
    main()
