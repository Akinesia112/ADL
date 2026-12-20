"""Shared helpers for every table, figure and number in the paper.

All numbers come from results/tables/cells.csv (or, for T22-T26, text_and_shared.csv).
This module fixes the paper's sign convention in one place:

    cells.csv stores  G     = mean(random) - target   (positive = the lesion hurts MORE than random)
    the paper reports Delta = target - mean(random)   (negative = the lesion hurts more than random)

so Delta = -G and the interval flips: [lo, hi]_Delta = [-G_hi, -G_lo].
Accuracies are stored as fractions in cells.csv and printed as percentages.

Usage from a script in paper/scripts/:

    from adlpaper import cells, one, delta, MAIN, fmt_delta, Vals
    r = one(exp="T27d", mask="B_media_excl", size="1.0", task="face_emotion")
    d, lo, hi = delta(r)                    # -16.2, -19.2, -13.2
    v = Vals("e2")                          # collects \\val{...} macros + provenance
    v.add("B1.face.delta", fmt_delta(d), r) # -> tables/vals_e2.tex, tables/vals_e2.prov.csv
    v.write()
"""
import csv
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent
TABLES = REPO / "results" / "tables"
OUT_TABLES = PAPER / "tables"
OUT_FIGS = PAPER / "figures"

# Column names in cells.csv (Chinese headers kept as they are in the file).
C_EXP, C_CITE, C_KIND, C_MASK, C_SIZE = "實驗", "可引用", "性質", "遮罩", "大小 %"
C_WHERE, C_SPLIT, C_BANK, C_TASKNAME, C_TASK = "歸零位置", "切分", "題庫", "任務", "任務代號"
C_OWN, C_N, C_UNITS = "自身任務", "題數", "抽樣單位數"
C_BASE, C_TGT, C_RND, C_RND_EACH = "原模型正確率", "目標正確率", "隨機平均正確率", "隨機各組正確率"
C_G, C_GLO, C_GHI, C_VERDICT = "G", "G 下界", "G 上界", "範圍"
C_GAUC, C_GAUCLO, C_GAUCHI, C_AUC_T, C_AUC_R = "G_AUROC", "G_AUROC 下界", "G_AUROC 上界", "目標 AUROC", "隨機 AUROC"
C_INV_T, C_INV_R = "目標無效率", "隨機無效率"
C_NEU_B, C_NEU_T, C_NEU_R = "原模型答中性", "目標答中性", "隨機答中性"
C_NOTE = "備註"

WHERE = {"media": "媒體 token", "all": "所有位置", "post": "媒體之後"}
SPLIT = {"test": "測試集", "val": "驗證集", "all": "全部題目"}

# The paper's three main lesions (owner decision, 2026-12-21) and the pre-registered B size.
# name -> (mask family in cells.csv, size %, experiment whose test rows are the nine-task result, own task)
MAIN = {
    "A": dict(mask="A_media_spec", size="5.0", exp="T15", own="scene"),
    "B": dict(mask="B_media_excl", size="1.0", exp="T27d", own="face_emotion"),
    "C": dict(mask="C_media_excl2", size="1.0", exp="T18", own="voice_emotion"),
}
B5 = dict(mask="B_media_excl", size="5.0", exp="T16", own="face_emotion")  # pre-registered size

TASKS9 = ["scene", "object", "face_emotion", "voice_emotion", "face_sex", "voice_sex",
          "voice_sentence", "face_age", "voice_age"]
TASK_LABEL = {
    "scene": "Scene", "object": "Object", "face_emotion": "Face emo.", "voice_emotion": "Voice emo.",
    "face_sex": "Face sex", "voice_sex": "Voice sex", "voice_sentence": "Sentence",
    "face_age": "Face age", "voice_age": "Voice age",
}
# Fixed colours (Okabe-Ito, colour-blind safe), markers and line styles so the three lesions also
# separate in greyscale. Use these in every figure.
STYLE = {
    "A": dict(color="#0072B2", marker="o", ls="-", label="Scene lesion"),
    "B": dict(color="#D55E00", marker="s", ls="--", label="Face lesion"),
    "C": dict(color="#009E73", marker="^", ls="-.", label="Voice lesion"),
    "random": dict(color="#7F7F7F", marker="x", ls=":", label="Random (layer-matched)"),
}

_cells = None


def cells():
    """All rows of cells.csv as dicts, each with '_line' = 1-based line number in the file."""
    global _cells
    if _cells is None:
        with open(TABLES / "cells.csv", encoding="utf-8-sig", newline="") as f:
            _cells = [dict(r, _line=i) for i, r in enumerate(csv.DictReader(f), start=2)]
    return _cells


def find(exp=None, mask=None, size=None, task=None, split="test", where="media", bank=None,
         n=None, citable=True):
    """Rows matching the filters. split/where take 'test'|'val'|'all' and 'media'|'all'|'post' or None."""
    out = []
    for r in cells():
        if exp is not None and r[C_EXP] != exp: continue
        if mask is not None and r[C_MASK] != mask: continue
        if size is not None and r[C_SIZE] != str(size): continue
        if task is not None and r[C_TASK] != task: continue
        if split is not None and r[C_SPLIT] != SPLIT[split]: continue
        if where is not None and r[C_WHERE] != WHERE[where]: continue
        if bank is not None and bank not in r[C_BANK]: continue
        if n is not None and r[C_N] != str(n): continue
        if citable is not None and (r[C_CITE] == "是") != citable: continue
        out.append(r)
    return out


def one(**kw):
    """Exactly one matching row, or an error that lists what matched."""
    rows = find(**kw)
    if len(rows) != 1:
        raise LookupError(f"{kw}: expected 1 row, got {len(rows)} (lines {[r['_line'] for r in rows][:8]})")
    return rows[0]


def f(r, col):
    return float(r[col])


def acc(r, col=C_TGT):
    """Accuracy in percent."""
    return 100 * float(r[col])


def delta(r):
    """(Delta, lo, hi) in points, paper sign: target - mean random; negative = hurts more than random."""
    return -f(r, C_G), -f(r, C_GHI), -f(r, C_GLO)


def delta_auc(r):
    """Same for AUROC, in AUROC points (x100)."""
    return -f(r, C_GAUC), -f(r, C_GAUCHI), -f(r, C_GAUCLO)


def passes_own(r):
    d, lo, hi = delta(r)
    return d <= -5 and hi < 0


def within_limit(r):
    """Off-target rule: |Delta| <= 5 or the 95% interval contains 0."""
    d, lo, hi = delta(r)
    return abs(d) <= 5 or (lo <= 0 <= hi)


def selective(rows, own):
    """The paper's selectivity criterion over a list of task rows (own = task code)."""
    return all(passes_own(r) if r[C_TASK] == own else within_limit(r) for r in rows)


def num(x, nd=1):
    """Signed number with a real minus sign for LaTeX math: -16.2 -> '$-$16.2', 0.04 -> '0.0'."""
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$") if s.startswith("-") else s


def signed(x, nd=1):
    """Like num but with an explicit plus for positive values."""
    s = num(x, nd)
    return s if s.startswith("$-$") or float(s) == 0 else "+" + s


def fmt_delta(d, nd=1):
    return signed(d, nd)


def fmt_ci(lo, hi, nd=1):
    return f"[{num(lo, nd)}, {num(hi, nd)}]"


def fmt_delta_ci(r, nd=1):
    d, lo, hi = delta(r)
    return f"{signed(d, nd)} {fmt_ci(lo, hi, nd)}"


class Vals:
    r"""Collects named values for prose. Writes tables/vals_<name>.tex (macros read by \val{key})
    and tables/vals_<name>.prov.csv (key, printed value, source file, source line) for the number audit."""

    def __init__(self, name):
        self.name, self.items = name, []

    def add(self, key, text, row=None, source="results/tables/cells.csv", note=""):
        line = row["_line"] if isinstance(row, dict) else (row or "")
        self.items.append((key, text, source, line, note))
        return text

    def write(self):
        OUT_TABLES.mkdir(exist_ok=True)
        keys = [k for k, *_ in self.items]
        assert len(keys) == len(set(keys)), "duplicate keys"
        with open(OUT_TABLES / f"vals_{self.name}.tex", "w", encoding="utf-8") as fh:
            fh.write("% generated by paper/scripts; do not edit\n")
            for k, text, *_ in self.items:
                fh.write(f"\\expandafter\\def\\csname adlval@{k}\\endcsname{{{text}}}\n")
        with open(OUT_TABLES / f"vals_{self.name}.prov.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["key", "printed", "source", "line", "note"])
            w.writerows(self.items)


# ---- figures -------------------------------------------------------------------------------------
COL_W = 3.25      # CVPR column width, inches
TEXT_W = 6.875    # CVPR text width, inches


def setup_mpl():
    """Matplotlib defaults for every figure: vector PDF, embedded TrueType fonts, Times-like serif,
    8 pt text at final size (never below 7 pt). Draw at final size: COL_W or TEXT_W wide."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    })
    return plt
