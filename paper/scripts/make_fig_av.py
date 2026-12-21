"""Figure: what breaks when face and voice are given together. Emotion accuracy with the face only, the
voice only, and both (audio-visual), for the intact model, the Face-1% lesion and the Voice-1% lesion, each
with the mean of its three layer-matched random masks. CREMA-D test set and RAVDESS (24 new actors).

Face is the main 1% size (chosen post hoc); its audio-visual (T21) and RAVDESS (T20) runs were added on
2026-12-21. The pre-registered Face-5% runs are in tab_app_ravdess.
Rows of cells.csv (media tokens; in the audio-visual task the mask is zeroed at both the video and the
audio tokens): CREMA-D unimodal T27d (Face-1%) / T18 (Voice-1%), audio-visual T21; RAVDESS T20 (rav_*).
Output: figures/fig_av.pdf + .prov.csv.
    python3 paper/scripts/make_fig_av.py      (or from paper/: python3 scripts/make_fig_av.py)
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import C_BASE, C_RND, C_TGT, COL_W, MAIN, OUT_FIGS, STYLE, one, setup_mpl

NAME = "fig_av"
N_OPTIONS = 6   # six emotion options on both datasets (adl/tasks.py EMOTIONS, adl/manifest.py RAV_EMOTIONS)
LESIONS = [  # (label, family, mask, size, {dataset: {condition: experiment}})
    # Face-1%: nine-task rows from the size sweep (T27d); audio-visual and RAVDESS rows added on 2026-12-21
    ("Face-1% lesion", "B", MAIN["B"]["mask"], MAIN["B"]["size"],
     {"cremad": {"face": "T27d", "voice": "T27d", "av": "T21"}, "ravdess": {c: "T20" for c in ("face", "voice", "av")}}),
    ("Voice-1% lesion", "C", MAIN["C"]["mask"], MAIN["C"]["size"],
     {"cremad": {"face": "T18", "voice": "T18", "av": "T21"}, "ravdess": {c: "T20" for c in ("face", "voice", "av")}}),
]
TASK = {"cremad": {"face": "face_emotion", "voice": "voice_emotion", "av": "av_emotion"},
        "ravdess": {"face": "rav_face_emotion", "voice": "rav_voice_emotion", "av": "rav_av_emotion"}}
DATASETS = [("cremad", "CREMA-D (test set)"), ("ravdess", "RAVDESS (new actors)")]
CONDS = [("face", "Face"), ("voice", "Voice"), ("av", "Face +\nvoice")]
HATCH = {"B": "////", "C": "...."}


def main():
    plt = setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact final size; axes are placed in inches
    plt.rcParams["hatch.linewidth"] = 0.5
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    W, H = COL_W, 1.8
    fig = plt.figure(figsize=(W, H))
    L, R, B, T, gap = 0.47, 0.02, 0.36, 0.36, 0.10
    pw = (W - L - R - gap) / 2
    axes = [fig.add_axes([(L + k * (pw + gap)) / W, B / H, pw / W, (H - B - T) / H]) for k in range(2)]
    prov = []
    bw = 0.26
    for a, (ds, title) in zip(axes, DATASETS):
        for i, (cond, _) in enumerate(CONDS):
            base = None
            for j, (lab, fam, mask, size, exps) in enumerate(LESIONS):
                r = one(exp=exps[ds][cond], mask=mask, size=size, task=TASK[ds][cond])
                b0, rnd, tgt = (100 * float(r[c]) for c in (C_BASE, C_RND, C_TGT))
                assert base is None or abs(base - b0) < 1e-9, "intact accuracy differs between rows"
                base = b0
                x = i + j * bw   # intact at i - bw, Face at i, Voice at i + bw
                st = STYLE[fam]
                a.bar(x, tgt, bw, color=st["color"], edgecolor="black", lw=0.5, hatch=HATCH[fam], zorder=2)
                a.plot([x - bw * 0.3, x + bw * 0.3], [rnd, rnd], color="0.35", lw=1.3, zorder=3,
                       solid_capstyle="butt")
                for q, v in (("random mean", rnd), ("lesion", tgt)):
                    prov.append(dict(figure=NAME, dataset=ds, condition=cond, series=f"{lab}: {q}",
                                     task=TASK[ds][cond], value=f"{v:.4f}", experiment=exps[ds][cond],
                                     source="results/tables/cells.csv", line=r["_line"]))
                if j == 0:
                    prov.append(dict(figure=NAME, dataset=ds, condition=cond, series="intact",
                                     task=TASK[ds][cond], value=f"{base:.4f}", experiment=exps[ds][cond],
                                     source="results/tables/cells.csv", line=r["_line"]))
            a.bar(i - bw, base, bw, color="white", edgecolor="black", lw=0.6, zorder=2)
        a.axhline(100 / N_OPTIONS, color="0.35", lw=0.6, ls=(0, (1.5, 1.5)), zorder=4)
        a.set_xticks(range(len(CONDS)), [c for _, c in CONDS])
        a.tick_params(axis="x", length=0, pad=2)
        a.set_xlim(-0.55, len(CONDS) - 0.45)
        a.set_ylim(0, 70)
        a.set_title(title, fontsize=7, pad=2)
    axes[0].set_ylabel("Emotion accuracy (%)", labelpad=1)
    axes[1].set_yticklabels([])
    axes[0].set_yticks([0, 100 / N_OPTIONS, 40, 60], ["0", f"{100 / N_OPTIONS:.1f}", "40", "60"])
    axes[1].set_yticks([0, 100 / N_OPTIONS, 40, 60])

    handles = [Patch(facecolor="white", edgecolor="black", lw=0.6, label="Intact"),
               Patch(facecolor=STYLE["B"]["color"], edgecolor="black", lw=0.5, hatch=HATCH["B"],
                     label=LESIONS[0][0]),
               Patch(facecolor=STYLE["C"]["color"], edgecolor="black", lw=0.5, hatch=HATCH["C"],
                     label="Voice-1% lesion"),
               Line2D([], [], color="0.35", lw=1.3, label="Random mask (mean of 3)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7,
               handlelength=1.4, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
    fig.text(0.5, 0.02 / H, "Input given to the model", ha="center", va="bottom", fontsize=8)

    OUT_FIGS.mkdir(exist_ok=True)
    fig.savefig(OUT_FIGS / f"{NAME}.pdf")
    with open(OUT_FIGS / f"{NAME}.prov.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0]))
        w.writeheader()
        w.writerows(prov)
    print(f"wrote {OUT_FIGS / NAME}.pdf ({len(prov)} prov rows)")


if __name__ == "__main__":
    main()
