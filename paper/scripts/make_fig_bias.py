"""Figure: the evaluation pitfall. On its own CREMA-D test task, each emotion lesion pushes the model to
answer "neutral"; accuracy floors at chance (1/6) while macro AUROC from the option logits shows how much
discrimination is left.

Rows of cells.csv (test set, media tokens): Face-1% T27d, Face-5% T16, Voice-1% T18, Voice-5% T18.
The intact model's AUROC is not in cells.csv; it comes from the T22 rows of text_and_shared.csv.
Output: figures/fig_bias.pdf + .prov.csv.
    python3 paper/scripts/make_fig_bias.py      (or from paper/: python3 scripts/make_fig_bias.py)
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (B5, C_AUC_R, C_AUC_T, C_BASE, C_NEU_B, C_NEU_R, C_NEU_T, C_RND, C_TGT, COL_W, MAIN,
                      OUT_FIGS, STYLE, TABLES, TASK_LABEL, one, setup_mpl)

NAME = "fig_bias"
N_OPTIONS = 6          # CREMA-D emotion options (adl/tasks.py EMOTIONS); chance accuracy = 1/6
# (label, family for style, row spec); grouped by the task each lesion targets.
ROWS = [
    ("Face-1%", "B", dict(exp=MAIN["B"]["exp"], mask=MAIN["B"]["mask"], size=MAIN["B"]["size"], task="face_emotion")),
    ("Face-5%", "B", dict(exp=B5["exp"], mask=B5["mask"], size=B5["size"], task="face_emotion")),
    ("Voice-1%", "C", dict(exp=MAIN["C"]["exp"], mask=MAIN["C"]["mask"], size=MAIN["C"]["size"], task="voice_emotion")),
    ("Voice-5%", "C", dict(exp="T18", mask=MAIN["C"]["mask"], size="5.0", task="voice_emotion")),
]
TS_TASK = {"face_emotion": "看臉情緒", "voice_emotion": "聽聲情緒"}   # T22 row names in text_and_shared.csv


def intact_auroc(task):
    """Intact-model macro AUROC (x100) for a CREMA-D test task from the T22 rows; must agree across masks."""
    with open(TABLES / "text_and_shared.csv", encoding="utf-8-sig", newline="") as fh:
        rows = [dict(r, _line=i) for i, r in enumerate(csv.DictReader(fh), start=2)]
    hits = [r for r in rows if r["實驗"] == "T22" and r["題目"] == TS_TASK[task] and r["指標"] == "AUROC"]
    vals = {r["原模型"] for r in hits}
    assert len(hits) >= 1 and len(vals) == 1, (task, vals)
    return float(hits[0]["原模型"]) / 100, hits[0]["_line"]


def main():
    plt = setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact final size; axes are placed in inches
    from matplotlib.lines import Line2D

    W, H = COL_W, 1.72
    fig = plt.figure(figsize=(W, H))
    L, R, B, T, gap = 0.74, 0.05, 0.42, 0.25, 0.12
    pw = (W - L - R - 2 * gap) / 3
    axes = [fig.add_axes([(L + k * (pw + gap)) / W, B / H, pw / W, (H - B - T) / H]) for k in range(3)]
    prov = []

    def add(series, task, quantity, value, source, line):
        prov.append(dict(figure=NAME, series=series, task=task, quantity=quantity, value=f"{value:.4f}",
                         source=source, line=line))

    ys = {lab: y for lab, y in zip([r[0] for r in ROWS], [3.25, 2.25, 0.75, -0.25])}
    for lab, fam, spec in ROWS:
        r = one(**spec)
        st = STYLE[fam]
        y = ys[lab]
        auc0, auc0_line = intact_auroc(spec["task"])
        vals = {  # panel -> (intact, random mean, lesion)
            0: (100 * float(r[C_BASE]), 100 * float(r[C_RND]), 100 * float(r[C_TGT])),
            1: (100 * float(r[C_NEU_B]), 100 * float(r[C_NEU_R]), 100 * float(r[C_NEU_T])),
            2: (auc0, float(r[C_AUC_R]), float(r[C_AUC_T])),
        }
        names = {0: "accuracy %", 1: "neutral answers %", 2: "macro AUROC"}
        for k, (v0, vr, vt) in vals.items():
            a = axes[k]
            a.plot([vr, vt], [y, y], color=st["color"], ls=st["ls"], lw=0.9, zorder=2)
            a.plot(v0, y, marker="|", ms=8, mew=1.3, color="black", ls="none", zorder=3)
            a.plot(vr, y, marker="x", ms=4, mew=0.9, color="0.45", ls="none", zorder=4)
            a.plot(vt, y, marker=st["marker"], ms=4.5 if st["marker"] == "^" else 4, color=st["color"],
                   ls="none", zorder=5)
            src_cells = "results/tables/cells.csv"
            add(lab, spec["task"], f"{names[k]} intact", v0,
                "results/tables/text_and_shared.csv" if k == 2 else src_cells, auc0_line if k == 2 else r["_line"])
            add(lab, spec["task"], f"{names[k]} random mean", vr, src_cells, r["_line"])
            add(lab, spec["task"], f"{names[k]} lesion", vt, src_cells, r["_line"])

    chance_acc = 100 / N_OPTIONS
    axes[0].axvline(chance_acc, color="0.35", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    axes[0].text(chance_acc + 1, 4.05, "chance", fontsize=7, color="0.3", ha="left", va="center")
    axes[2].axvline(0.5, color="0.35", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    axes[1].axvline(chance_acc, color="0.35", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)  # one sixth of the items are neutral
    axes[1].text(chance_acc + 3, 4.05, "true share", fontsize=7, color="0.3", ha="left", va="center")
    axes[2].text(0.51, 4.05, "chance", fontsize=7, color="0.3", ha="left", va="center")

    axes[0].set_xlim(10, 47)
    axes[0].set_xticks([chance_acc, 30, 40], [f"{chance_acc:.1f}", "30", "40"])
    axes[1].set_xlim(8, 104)
    axes[1].set_xticks([chance_acc, 50, 100], [f"{chance_acc:.1f}", "50", "100"])
    axes[2].set_xlim(0.47, 0.82)
    axes[2].set_xticks([0.5, 0.6, 0.7, 0.8], ["0.5", "0.6", "0.7", "0.8"])
    for a, t in zip(axes, ["Accuracy\n(%)", "\u201cNeutral\u201d\nanswers (%)", "Macro\nAUROC"]):
        a.set_xlabel(t, labelpad=2, linespacing=1.0)
        a.set_ylim(-0.75, 4.35)
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.axhline(1.5, color="0.8", lw=0.5)
        a.set_yticks([])
    axes[0].set_yticks(list(ys.values()), list(ys))
    fig.text(0.02 / W, (B + (H - B - T) * (2.75 + 0.75) / 5.1) / H, "Face emo.\ntask", fontsize=7,
             ha="left", va="center", rotation=90, linespacing=0.9)
    fig.text(0.02 / W, (B + (H - B - T) * (0.25 + 0.75) / 5.1) / H, "Voice emo.\ntask", fontsize=7,
             ha="left", va="center", rotation=90, linespacing=0.9)

    handles = [Line2D([], [], marker="|", ms=7, mew=1.3, color="black", ls="none", label="Intact"),
               Line2D([], [], marker="x", ms=4, mew=0.9, color="0.45", ls="none", label="Random mean"),
               Line2D([], [], marker=STYLE["B"]["marker"], ms=4, color=STYLE["B"]["color"], ls=STYLE["B"]["ls"],
                      lw=0.9, label="Face lesion"),
               Line2D([], [], marker=STYLE["C"]["marker"], ms=4.5, color=STYLE["C"]["color"],
                      ls=STYLE["C"]["ls"], lw=0.9, label="Voice lesion")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=7,
               handlelength=1.8, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.1)

    OUT_FIGS.mkdir(exist_ok=True)
    fig.savefig(OUT_FIGS / f"{NAME}.pdf")
    with open(OUT_FIGS / f"{NAME}.prov.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0]))
        w.writeheader()
        w.writerows(prov)
    print(f"wrote {OUT_FIGS / NAME}.pdf ({len(prov)} prov rows)")


if __name__ == "__main__":
    main()
