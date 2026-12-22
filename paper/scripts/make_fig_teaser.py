"""Figure (page 1 teaser): neuropsychology infers separable functions from a double dissociation
(patient X: face emotion impaired, voice emotion spared; patient Y: the reverse). We produce the same
pattern inside one omni-modal model by zeroing selected gate neurons only at video or only at audio tokens.

Left: drawn schematic (no photographs or dataset images). Right: measured crossover, Delta with 95% CI on
face emotion and voice emotion for the main Face-1% (T27d) and Voice-1% (T18) lesions, CREMA-D test set.
Output: figures/fig_teaser.pdf + .prov.csv.
    python3 paper/scripts/make_fig_teaser.py      (or from paper/: python3 scripts/make_fig_teaser.py)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import COL_W, MAIN, OUT_FIGS, STYLE, delta, one, setup_mpl

NAME = "fig_teaser"
TASKS = [("face_emotion", "Face\nemotion"), ("voice_emotion", "Voice\nemotion")]
LESIONS = [("B", "Face-1%"), ("C", "Voice-1%")]
GREY = "0.55"
LIGHT = {"B": "#F6D3BF", "C": "#BFE6D9"}   # tints of the Face / Voice colours for token fills


# ---- pictograms, drawn in an inch-based canvas ---------------------------------------------------
def face_icon(ax, x, y, r, color="black", lw=0.7):
    from matplotlib.patches import Arc, Circle
    ax.add_patch(Circle((x, y), r, fill=False, ec=color, lw=lw))
    for dx in (-0.38, 0.38):
        ax.add_patch(Circle((x + dx * r, y + 0.25 * r), 0.09 * r, color=color, lw=0))
    ax.add_patch(Arc((x, y - 0.05 * r), 1.0 * r, 0.8 * r, theta1=200, theta2=340, color=color, lw=lw))


def wave_icon(ax, x, y, w, h, color="black", lw=0.7):
    t = np.linspace(-1, 1, 120)
    env = np.cos(t * np.pi / 2) ** 1.5
    ax.plot(x + t * w / 2, y + 0.5 * h * env * np.sin(t * 7 * np.pi), color=color, lw=lw, solid_capstyle="round")


def text_icon(ax, x, y, s, color="black"):
    ax.text(x, y, s, ha="center", va="center", fontsize=7, color=color, style="italic")


def head_icon(ax, x, y, s, color="0.25"):
    from matplotlib.patches import Circle, Wedge
    ax.add_patch(Circle((x, y + 0.55 * s), 0.32 * s, color=color, lw=0))
    ax.add_patch(Wedge((x, y - 0.35 * s), 0.62 * s, 0, 180, color=color, lw=0))


def check(ax, x, y, s, color="black", lw=1.1):
    ax.plot([x - 0.5 * s, x - 0.15 * s, x + 0.55 * s], [y, y - 0.4 * s, y + 0.5 * s], color=color, lw=lw,
            solid_capstyle="round", solid_joinstyle="round")


def cross(ax, x, y, s, color="black", lw=1.1):
    ax.plot([x - 0.45 * s, x + 0.45 * s], [y - 0.45 * s, y + 0.45 * s], color=color, lw=lw, solid_capstyle="round")
    ax.plot([x - 0.45 * s, x + 0.45 * s], [y + 0.45 * s, y - 0.45 * s], color=color, lw=lw, solid_capstyle="round")


def main():
    plt = setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact final size; axes are placed in inches
    from matplotlib.patches import FancyBboxPatch, Rectangle

    W, H = COL_W, 2.3
    fig = plt.figure(figsize=(W, H))
    cv = fig.add_axes([0, 0, 1, 1])
    cv.set_xlim(0, W), cv.set_ylim(0, H), cv.axis("off")

    # ---- top band: the clinical double dissociation --------------------------------------------
    yb = 1.97
    cv.add_patch(FancyBboxPatch((0.03, yb - 0.25), W - 0.06, 0.53, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="0.96", ec="0.75", lw=0.5))
    cv.text(0.10, yb + 0.16, "Neuropsychology", fontsize=7, ha="left", va="center", weight="bold")
    cv.text(0.10, yb - 0.04, "double dissociation\n(schematic patients)", fontsize=7, ha="left",
            va="center", linespacing=0.95)
    for x0, who, face_ok in ((1.25, "Patient X", False), (2.38, "Patient Y", True)):
        head_icon(cv, x0, yb + 0.06, 0.19)
        cv.text(x0, yb - 0.16, who, fontsize=7, ha="center", va="center")
        for y, lab, ok in ((yb + 0.1, "Face emo.", face_ok), (yb - 0.1, "Voice emo.", not face_ok)):
            cv.text(x0 + 0.25, y, lab, fontsize=7, ha="left", va="center")
            (check if ok else cross)(cv, x0 + 0.78, y, 0.085, color="black" if ok else "#B00000")

    # ---- bottom left: one model, lesion at media-token positions only ---------------------------
    cv.text(0.10, 1.56, "One omni-modal model", fontsize=7, ha="left", va="center", weight="bold")
    segs = [("txt", 1), ("B", 5), ("C", 5), ("txt", 2)]   # token groups: text, video, audio, question
    cw, x0, ty, th = 0.093, 0.2, 0.28, 0.1
    layers_y = np.linspace(0.52, 1.22, 6)
    rng = np.random.default_rng(3)   # positions of the drawn "selected neurons": decoration only
    x = x0
    centers = {}
    for kind, n in segs:
        xs = x + cw * np.arange(n)
        for xi in xs:
            fc = "white" if kind == "txt" else LIGHT[kind]
            cv.add_patch(Rectangle((xi + 0.008, ty), cw - 0.016, th, fc=fc, ec="0.3", lw=0.5))
            for ly in layers_y:
                cv.plot(xi + cw / 2, ly, marker="o", ms=1.6, color="0.82", ls="none")
        if kind != "txt":
            centers[kind] = (xs[0] + xs[-1] + cw) / 2
            st = STYLE[kind]
            picks = rng.choice(len(layers_y), 3, replace=False)
            for li in picks:
                cv.plot(xs + cw / 2, [layers_y[li]] * n, marker=st["marker"], ms=2.6, color=st["color"],
                        ls="none", zorder=3)
            cv.add_patch(Rectangle((xs[0] + 0.004, layers_y[0] - 0.06), cw * n - 0.008,
                                   layers_y[-1] - layers_y[0] + 0.12, fc="none", ec=st["color"], lw=0.7,
                                   ls=st["ls"], zorder=2))
        x = xs[-1] + cw + (0.09 if kind == "B" else 0.03)
    gx1 = x - 0.03
    cv.text(x0 - 0.06, (layers_y[0] + layers_y[-1]) / 2, "layers", rotation=90, fontsize=7, ha="center",
            va="center", color="0.3")
    # icons under the token groups
    face_icon(cv, centers["B"], ty - 0.13, 0.065)
    wave_icon(cv, centers["C"], ty - 0.13, 0.2, 0.11)
    text_icon(cv, x0 + cw / 2, ty - 0.13, "text")
    text_icon(cv, gx1 - cw, ty - 0.13, "question")
    # lesion labels above the spans
    for k, lab in (("B", "Face lesion\n(video tokens)"), ("C", "Voice lesion\n(audio tokens)")):
        cv.text(centers[k], layers_y[-1] + 0.08, lab, fontsize=7, ha="center", va="bottom",
                color="black", linespacing=0.9)

    # ---- bottom right: measured crossover -------------------------------------------------------
    pl, pb, pw, ph = 2.05, 0.3, 1.15, 1.18
    ax = fig.add_axes([pl / W, pb / H, pw / W, ph / H])
    prov = []
    xs = np.arange(len(TASKS))
    for fam, lab in LESIONS:
        st = STYLE[fam]
        m = MAIN[fam]
        ds, los, his = [], [], []
        for task, _ in TASKS:
            r = one(exp=m["exp"], mask=m["mask"], size=m["size"], task=task)
            d, lo, hi = delta(r)
            ds.append(d), los.append(lo), his.append(hi)
            prov.append(dict(figure=NAME, series=lab, task=task, quantity="delta", value=f"{d:.4f}",
                             lo=f"{lo:.4f}", hi=f"{hi:.4f}", experiment=m["exp"],
                             source="results/tables/cells.csv", line=r["_line"]))
        ds, los, his = map(np.array, (ds, los, his))
        ax.errorbar(xs, ds, yerr=[ds - los, his - ds], color=st["color"], ls=st["ls"], marker=st["marker"],
                    ms=4.5 if st["marker"] == "^" else 4, lw=1.1, elinewidth=0.8, capsize=1.5, zorder=3)
        lead = int(np.argmin(ds))   # label under the impaired end
        ax.text(xs[lead], los[lead] - 1.0, lab, color="black", fontsize=7, ha="center", va="top")
    ax.axhline(0, color="0.3", lw=0.5, zorder=1)
    ax.axhline(-5, color="0.45", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    ax.set_xticks(xs, [t for _, t in TASKS])
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(-23.5, 2)
    ax.set_yticks([-20, -15, -10, -5, 0])
    ax.set_ylabel(r"$\Delta$ accuracy (points)", labelpad=1)
    ax.tick_params(axis="x", length=0, pad=2)
    cv.text(pl + pw / 2 - 0.12, 1.56, "Measured (CREMA-D test set)", fontsize=7, ha="center", va="center", weight="bold")

    OUT_FIGS.mkdir(exist_ok=True)
    fig.savefig(OUT_FIGS / f"{NAME}.pdf")
    with open(OUT_FIGS / f"{NAME}.prov.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0]))
        w.writeheader()
        w.writerows(prov)
    print(f"wrote {OUT_FIGS / NAME}.pdf ({len(prov)} prov rows)")


if __name__ == "__main__":
    main()
