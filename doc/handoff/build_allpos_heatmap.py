"""T27a/T28 heatmaps in the style of fig/01_九項能力熱圖.png: masks zeroed at all positions.

Values are -G (points) from results/runs/t27a_report_test.txt and t28_report_test.txt, so a drop is negative
and green means better than the random masks. Red frames mark the T8 violations (|G| > 5 and the CI excludes 0).

    python doc/handoff/build_allpos_heatmap.py [--font /path/to/NotoSansCJKtc-Regular.otf]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

FIG = Path(__file__).resolve().parent / "fig"
C = {"white": "FFFFFF", "ink": "132D3E", "muted": "506878", "teal": "087D76", "teal_dark": "055D59",
     "blue": "285B98", "orange": "B35A20", "red": "C0392B"}
ROW_COLORS = [C["teal"], C["blue"], C["orange"]]
COLUMNS = ["場景", "物體", "看臉\n情緒", "聽聲\n情緒", "看臉\n性別", "聽聲\n性別", "聽懂\n句子", "看臉\n年齡", "聽聲\n年齡"]
OWN = [0, 2, 3]

# -G at all positions. T27a: A_media_spec 5%, B_media_excl 5%, C_media_excl2 1% (same items as t14_test_media).
T27a = np.array([
    [-11.9, 0.0, +0.4, +2.3, -0.9, -1.1, 0.0, +2.4, +5.3],
    [+1.6, 0.0, -18.7, +8.0, 0.0, +4.7, 0.0, -4.9, -10.9],
    [-0.8, 0.0, -2.2, -13.1, +0.2, +5.8, 0.0, 0.0, +2.0],
])
T27_FAIL = [(1, 3), (1, 8), (2, 5)]
# B row replaced by T28's B_all_excl 2% (T19 fresh test items).
FINAL = T27a.copy()
FINAL[1] = [-1.5, +0.3, -14.4, -1.7, 0.0, +1.8, 0.0, -0.4, +2.4]
FINAL_FAIL = [(2, 5)]


def hex_(v):
    return "#" + v


def signed(x):
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}".replace("-", "−")


def draw(values, fails, rows, note, name, font):
    fig = plt.figure(figsize=(12.0, 3.77))
    ax = fig.add_axes([0.015, 0.035, 0.97, 0.94])
    ax.set_xlim(-1.42, 9.02)
    ax.set_ylim(-0.35, 4.32)
    ax.axis("off")
    text = lambda x, y, s, size, color, **kw: ax.text(x, y, s, fontsize=size, fontproperties=font,
                                                     color=hex_(color), **kw)
    for i, label in enumerate(COLUMNS):
        text(i + 0.5, 3.62, label, 13, C["muted"], ha="center", va="center", linespacing=1.18)
    for r, label in enumerate(rows):
        y = 2.13 - r * 0.91
        text(-0.12, y + 0.405, label, 14, ROW_COLORS[r], ha="right", va="center")
        for col in range(9):
            v = values[r, col]
            if v <= -15:
                fill, color = "1C477D", C["white"]
            elif v <= -10:
                fill, color = "3266A0", C["white"]
            elif v <= -5:
                fill, color = "A6C6E5", C["ink"]
            elif v < -0.01:
                fill, color = "E6EEF7", C["ink"]
            elif v >= 5:
                fill, color = "B5E2D3", C["teal_dark"]
            elif v > 0.01:
                fill, color = "E1F2ED", C["teal_dark"]
            else:
                fill, color = "F1F4F5", C["muted"]
            own = col == OWN[r]
            ax.add_patch(Rectangle((col + 0.025, y), 0.95, 0.81, facecolor=hex_(fill),
                                   edgecolor=hex_(ROW_COLORS[r] if own else "FFFFFF"),
                                   linewidth=2.5 if own else 0.8))
            if (r, col) in fails:
                ax.add_patch(Rectangle((col + 0.07, y + 0.045), 0.86, 0.72, facecolor="none",
                                       edgecolor=hex_(C["red"]), linewidth=2.2, linestyle=(0, (4, 2))))
            text(col + 0.5, y + 0.405, signed(v), 14, color, ha="center", va="center")
    text(-1.30, -0.17, "單位為百分點     深藍表示下降較多     綠色表示比隨機遮罩好     粗框表示目標能力     紅色虛線表示未通過標準" + note,
         11.3, C["muted"], ha="left", va="center")
    path = FIG / name
    fig.savefig(path, dpi=220, facecolor="white", pad_inches=0.03)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", help="Noto Sans CJK TC file; default: the one matplotlib finds")
    a = ap.parse_args()
    if a.font:
        fm.fontManager.addfont(a.font)
        font = fm.FontProperties(fname=a.font)
    else:
        font = fm.FontProperties(family="Noto Sans CJK TC")
    print(draw(T27a, T27_FAIL, ["A  場景", "B  看臉", "C  聽聲"], "", "06_T27a全遮熱圖.png", font))
    print(draw(FINAL, FINAL_FAIL, ["A  場景", "B  看臉", "C  聽聲"], "     B 為 T28 新遮罩", "07_全遮最終熱圖.png", font))


if __name__ == "__main__":
    main()
