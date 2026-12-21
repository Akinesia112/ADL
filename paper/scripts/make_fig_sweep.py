"""Figure: size sweep 0.01%-50%. Own-task Delta (95% CI) per lesion family, which sizes pass the
selectivity criterion, the main operating points, and the post hoc end sizes.

Rows: T27d (test set, media tokens) for every size it ran; T15 (Scene 5%), T16 (Face 5%) and
T18 (Voice 1%, 5%) for the sizes T27d did not rerun. Output: figures/fig_sweep.pdf + .prov.csv.
    python3 paper/scripts/make_fig_sweep.py      (or from paper/: python3 scripts/make_fig_sweep.py)
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import (C_KIND, C_SIZE, C_TASK, MAIN, OUT_FIGS, STYLE, COL_W, TASKS9, delta, find,
                      selective, setup_mpl)

NAME = "fig_sweep"
FAMS = ["A", "B", "C"]
SHORT = {"A": "Scene", "B": "Face", "C": "Voice"}
# Sizes that T27d did not rerun, and the experiment whose test rows stand in for them.
FILL = {"A": {"5.0": "T15"}, "B": {"5.0": "T16"}, "C": {"1.0": "T18", "5.0": "T18"}}
# Operating points to highlight: (family, size, label). Face-5% is the pre-registered Face size.
POINTS = [("A", "5.0", "Scene-5%"), ("B", "1.0", "Face-1%"), ("B", "5.0", "Face-5%\n(pre-reg.)"),
          ("C", "1.0", "Voice-1%")]
POST_HOC_KIND = "看過結果才加"   # 性質 of rows whose size was added after seeing results
DODGE = {"A": 10 ** -0.035, "B": 1.0, "C": 10 ** 0.035}


def sweep(fam):
    """{size: (exp, nine rows)} for one family, every size it was tested at on the test set."""
    m = MAIN[fam]["mask"]
    sizes = {r[C_SIZE] for r in find(exp="T27d", mask=m)} | set(FILL[fam])
    out = {}
    for s in sorted(sizes, key=float):
        exp = FILL[fam].get(s, "T27d")
        rows = find(exp=exp, mask=m, size=s)
        assert sorted(r[C_TASK] for r in rows) == sorted(TASKS9), (fam, s, exp, len(rows))
        out[s] = (exp, rows)
    return out


def main():
    plt = setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the exact final size; axes are placed in inches
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    data = {f: sweep(f) for f in FAMS}
    prov = []
    post_hoc = sorted({s for f in FAMS for s, (exp, rows) in data[f].items()
                       if exp == "T27d" and rows[0][C_KIND] == POST_HOC_KIND}, key=float)
    assert post_hoc == ["0.01", "50.0"], post_hoc  # what the caption says

    W, H = COL_W, 2.25  # final size in inches; axes placed in inches so the PDF is exactly W x H
    fig = plt.figure(figsize=(W, H))
    box = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])
    L, R = 0.43, 0.06
    sx = box(L, 0.5, W - L - R, 0.36)
    ax = box(L, 0.93, W - L - R, 1.12)
    ax.sharex(sx)
    ax.tick_params(labelbottom=False)
    xmin, xmax = 0.006, 85
    for a in (ax, sx):
        for s in post_hoc:  # light band behind the post hoc sizes
            x = float(s)
            a.axvspan(x / 1.45, x * 1.45, color="0.92", lw=0, zorder=0)

    ax.axhline(0, color="0.3", lw=0.5, zorder=1)
    ax.axhline(-5, color="0.45", lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    ax.text(xmax / 1.1, -5.6, r"$\Delta=-5$", ha="right", va="top", fontsize=7, color="0.35")

    passing = {}
    for f in FAMS:
        st = STYLE[f]
        own = MAIN[f]["own"]
        xs, ys = [], []
        passing[f] = []
        for s, (exp, rows) in data[f].items():
            r = next(r for r in rows if r[C_TASK] == own)
            d, lo, hi = delta(r)
            ok = selective(rows, own)
            if ok:
                passing[f].append(float(s))
            x = float(s) * DODGE[f]
            xs.append(x), ys.append(d)
            ax.errorbar(x, d, yerr=[[d - lo], [hi - d]], fmt="none", ecolor=st["color"], elinewidth=0.8,
                        capsize=0, zorder=3)
            ax.plot(x, d, marker=st["marker"], ms=4.2 if st["marker"] != "^" else 4.8, mec=st["color"],
                    mew=0.9, mfc=st["color"] if ok else "white", ls="none", zorder=4)
            prov.append(dict(figure=NAME, series=f"{SHORT[f]} lesion", size=s, task=own, quantity="delta",
                             value=f"{d:.4f}", lo=f"{lo:.4f}", hi=f"{hi:.4f}", selective=ok, experiment=exp,
                             source="results/tables/cells.csv", line=r["_line"],
                             nine_task_lines=" ".join(str(q["_line"]) for q in rows)))
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=1.0, zorder=2)

    # main operating points: ring + label
    offsets = {"Scene-5%": (20, 11), "Face-1%": (-27, -15), "Face-5%\n(pre-reg.)": (-34, -15),
               "Voice-1%": (32, 2)}
    for f, s, lab in POINTS:
        exp, rows = data[f][s]
        d = delta(next(r for r in rows if r[C_TASK] == MAIN[f]["own"]))[0]
        x = float(s) * DODGE[f]
        ax.plot(x, d, marker="o", ms=9, mfc="none", mec="black", mew=0.7, zorder=5)
        dx, dy = offsets[lab]
        ax.annotate(lab, (x, d), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                    ha="center", va="center", linespacing=0.9,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.2", shrinkA=0, shrinkB=4.5))

    ax.set_ylabel(r"Own-task $\Delta$ (points)")
    ax.set_ylim(-34, 3.5)
    ax.set_yticks([-30, -20, -10, 0])
    ax.tick_params(axis="x", which="both", length=0)

    handles = [Line2D([], [], color=STYLE[f]["color"], ls=STYLE[f]["ls"], marker=STYLE[f]["marker"],
                      ms=4, lw=1.0, label=STYLE[f]["label"].replace(" lesion", "")) for f in FAMS]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=7, handlelength=2.4,
              handletextpad=0.4, borderaxespad=0.15, labelspacing=0.2, title="Lesion", title_fontsize=7,
              alignment="left")
    handles = [Line2D([], [], color="0.2", marker="s", ls="none", ms=4, mfc="0.2", label="passes criterion"),
                Line2D([], [], color="0.2", marker="s", ls="none", ms=4, mfc="white", label="fails"),
                Line2D([], [], color="black", marker="o", ls="none", ms=8, mfc="none", mew=0.7,
                       label="operating point")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7,
              handlelength=2.0, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)

    # lower strip: passing range per family
    for i, f in enumerate(FAMS):
        y = 2 - i
        st = STYLE[f]
        tested = [float(s) for s in data[f]]
        lo, hi = min(passing[f]), max(passing[f])
        assert all(lo <= x <= hi for x in passing[f]) and \
            all((x in passing[f]) == (lo <= x <= hi) for x in tested), f"non-contiguous passing range {f}"
        sx.add_patch(Rectangle((lo / 1.12, y - 0.28), hi * 1.12 - lo / 1.12, 0.56, facecolor=st["color"],
                               edgecolor=st["color"], hatch={"A": "", "B": "////", "C": "...."}[f], lw=0.6,
                               alpha=0.9, zorder=3))
        fmt = lambda v: f"{v:g}"
        sx.text(lo / 1.3, y, f"{fmt(lo)}\u2013{fmt(hi)}%", ha="right", va="center", fontsize=7)
        prov.append(dict(figure=NAME, series=f"{SHORT[f]} lesion", size=f"{lo:g}-{hi:g}", task=MAIN[f]["own"],
                         quantity="passing range (selective() over nine rows)", value="", lo="", hi="",
                         selective=True, experiment="", source="results/tables/cells.csv", line="",
                         nine_task_lines=""))
    sx.set_yticks([2, 1, 0], [SHORT[f] for f in FAMS])
    sx.set_ylim(-0.6, 2.6)
    sx.tick_params(axis="y", length=0)
    sx.text(-0.03, 1.0, "Passes:", transform=sx.transAxes, ha="right", va="bottom", fontsize=7)
    sx.spines["left"].set_visible(False)

    sx.set_xscale("log")
    sx.set_xlim(xmin, xmax)
    ticks = sorted({float(s) for f in FAMS for s in data[f]})
    post = {float(s) for s in post_hoc}
    sx.set_xticks(ticks, [f"{t:g}\npost hoc" if t in post else f"{t:g}" for t in ticks])
    for t, lab in zip(ticks, sx.get_xticklabels()):
        if t in post:
            lab.set_color("0.4")
    sx.xaxis.set_minor_locator(plt.NullLocator())
    sx.set_xlabel("Lesion size (% of all gate neurons)")

    OUT_FIGS.mkdir(exist_ok=True)
    fig.savefig(OUT_FIGS / f"{NAME}.pdf", bbox_inches=None)  # exact W x H, not cropped
    with open(OUT_FIGS / f"{NAME}.prov.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov[0]))
        w.writeheader()
        w.writerows(prov)
    print(f"wrote {OUT_FIGS / NAME}.pdf ({len(prov)} prov rows)")


if __name__ == "__main__":
    main()
