"""Per-emotion recall under the Face-1% lesion (face emotion) and the Voice-1% lesion (voice emotion).

Reads analysis/per_emotion.csv (written by make_a_offline_b1.py). Output: figures/fig_per_emotion.pdf
+ .prov.csv. Recall = share of the 100 items of each true emotion answered correctly (generated answer), %.
Random = mean of the 3 layer-matched random masks. Face-5% is drawn as a light open marker.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import COL_W, OUT_FIGS, PAPER, STYLE, setup_mpl  # noqa: E402

NAME = "fig_per_emotion"
SRC = PAPER / "analysis" / "per_emotion.csv"
EMOTIONS = ["ANG", "DIS", "FEA", "HAP", "SAD", "NEU"]
EMO_LABEL = {"ANG": "Ang.", "DIS": "Disg.", "FEA": "Fear", "HAP": "Happy", "SAD": "Sad", "NEU": "Neut."}
PANELS = [("b1", "face_emotion", "B", "Face emotion"),
          ("c1", "voice_emotion", "C", "Voice emotion")]


def load():
    with open(SRC, encoding="utf-8") as fh:
        return {(r["lesion"], r["task"], r["emotion"], r["condition"]): r for r in csv.DictReader(fh)}


def main():
    plt = setup_mpl()
    from matplotlib.lines import Line2D
    rows = load()
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.7), sharey=True)
    prov = []
    x = range(len(EMOTIONS))
    for ax, (lesion, task, key, title) in zip(axes, PANELS):
        st = STYLE[key]

        def get(les, emo, cond):
            r = rows[(les, task, emo, cond)]
            prov.append(dict(figure=NAME, panel=title, emotion=emo, series=f"{les}:{cond}",
                             value_pct=r["recall_pct"], source="paper/analysis/per_emotion.csv"))
            return float(r["recall_pct"])

        for i, emo in enumerate(EMOTIONS):
            intact, rnd, tgt = (get(lesion, emo, c) for c in ("intact", "random_mean", "target"))
            ax.plot([i, i], [rnd, tgt], color=st["color"], lw=0.8, alpha=0.6, zorder=1)
            ax.plot(i, intact, marker="_", color="black", ms=7, mew=1.0, ls="none", zorder=2)
            ax.plot(i, rnd, marker=STYLE["random"]["marker"], color=STYLE["random"]["color"], ms=4, mew=1.0,
                    ls="none", zorder=3)
            ax.plot(i, tgt, marker=st["marker"], color=st["color"], ms=4.2, ls="none", zorder=4)
            if lesion == "b1":
                ax.plot(i + 0.22, get("b5", emo, "target"), marker=st["marker"], mfc="white", mec=st["color"],
                        alpha=0.6, ms=3.6, mew=0.8, ls="none", zorder=4)
        ax.set_xticks(list(x))
        ax.set_xticklabels([EMO_LABEL[e] for e in EMOTIONS], rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.6, len(EMOTIONS) - 0.4)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", lw=0.4, color="0.88", zorder=0)
        ax.set_title(title, fontsize=8, pad=2)
    axes[0].set_ylabel("Recall (%)")
    handles = [Line2D([], [], marker="_", color="black", ls="none", ms=7, mew=1.0, label="Intact"),
               Line2D([], [], marker=STYLE["random"]["marker"], color=STYLE["random"]["color"], ls="none", ms=4,
                      mew=1.0, label="Random"),
               Line2D([], [], marker=STYLE["B"]["marker"], color=STYLE["B"]["color"], ls="none", ms=4.2,
                      label="Face 1%"),
               Line2D([], [], marker=STYLE["B"]["marker"], mfc="white", mec=STYLE["B"]["color"], alpha=0.6,
                      ls="none", ms=3.6, mew=0.8, label="Face 5%"),
               Line2D([], [], marker=STYLE["C"]["marker"], color=STYLE["C"]["color"], ls="none", ms=4.2,
                      label="Voice 1%")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.08), handletextpad=0.1,
               columnspacing=0.7, fontsize=7)
    fig.subplots_adjust(wspace=0.08)
    OUT_FIGS.mkdir(exist_ok=True)
    fig.savefig(OUT_FIGS / f"{NAME}.pdf")
    with open(OUT_FIGS / f"{NAME}.prov.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0]))
        w.writeheader()
        w.writerows(prov)
    print(f"wrote {OUT_FIGS / NAME}.pdf ({len(prov)} prov rows)")


if __name__ == "__main__":
    main()
