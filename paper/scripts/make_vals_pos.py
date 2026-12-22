"""Why position matters, \\val{pos.*}: where whole-prompt attribution lies, how much the 1% masks of
different abilities overlap, and in which layers their units sit.

    python3 paper/scripts/make_vals_pos.py   ->  paper/tables/vals_pos.tex, vals_pos.prov.csv

Sources (all under results/runs/masks/<family>/):
  masks.json  field top5_share_by_position = share of the summed (signed) attribution of the top 5% of units
              (by whole-prompt attribution score) that falls before, at and after the media tokens;
  target_<size>.npy = boolean mask, shape (layers, gate neurons) = (28, 18,944).
Families: A_attr, B_attr, C_attr = whole-prompt attribution (Scene, Face, Voice); B_media, C_media =
attribution at media tokens only; A_media_spec 5%, B_media_excl 1%, C_media_excl2 1% = our lesions.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import MAIN, REPO, Vals  # noqa: E402

v = Vals("pos")
MASKS = REPO / "results" / "runs" / "masks"
SHAPE = (28, 18944)
N = SHAPE[0] * SHAPE[1]
LATE = slice(19, 28)   # layer index 19-27 = layers 20-28 of 28: the last nine layers


def src(fam, name):
    return str((MASKS / fam / name).relative_to(REPO))


def mask(fam, size):
    m = np.load(MASKS / fam / f"target_{size}.npy")
    assert m.shape == SHAPE and m.dtype == bool, (fam, size, m.shape, m.dtype)
    info = json.loads((MASKS / fam / "masks.json").read_text())
    assert int(m.sum()) == info["fracs"][size]["n"], (fam, size)
    assert m.sum(axis=1).tolist() == info["fracs"][size]["per_layer"], (fam, size)  # same as masks.json
    return m


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


# ---- 1. share of whole-prompt attribution before / at / after the media ------------------------------
EXPECT_POST = {"A": 93, "B": 91, "C": 82}
for fam in ("A", "B", "C"):
    info = json.loads((MASKS / f"{fam}_attr" / "masks.json").read_text())
    sh = info["top5_share_by_position"]
    assert abs(sh["pre"] + sh["media"] + sh["post"] - 1) < 1e-3, sh
    post, media = round(100 * sh["post"]), round(100 * sh["media"])
    assert post == EXPECT_POST[fam], (fam, post)
    note = ("share of the summed attribution of the top 5% of units (whole-prompt attribution) at positions "
            "{}; masks.json top5_share_by_position")
    v.add(f"pos.share.post.{fam}", f"{post}", source=src(f"{fam}_attr", "masks.json"),
          note=note.format("after the media") + f" = {sh['post']:.4f}")
    v.add(f"pos.share.media.{fam}", f"{media}", source=src(f"{fam}_attr", "masks.json"),
          note=note.format("of the media tokens") + f" = {sh['media']:.4f}")

# ---- 2. overlaps of the 1% masks ---------------------------------------------------------------------
n1 = int(mask("B_attr", "1").sum())
v.add("pos.n1", thousands(n1), source=src("B_attr", "target_1.npy"),
      note=f"units in a 1% mask (of {N:,} gate neurons)")
OVERLAPS = [  # key, x, y, expected shared units, expected ratio to chance (rounded)
    ("attr.BC", "B_attr", "C_attr", 2076, 39),
    ("attr.AB", "A_attr", "B_attr", 1537, 29),
    ("attr.AC", "A_attr", "C_attr", 1105, 21),
    ("media.BC", "B_media", "C_media", 519, 10),
    ("final.BC", "B_media_excl", "C_media_excl2", 0, 0),
]
chance_all = set()
for key, fx, fy, exp_n, exp_x in OVERLAPS:
    x, y = mask(fx, "1"), mask(fy, "1")
    nx, ny = int(x.sum()), int(y.sum())
    assert nx == ny == n1, (fx, fy, nx, ny)
    shared = int((x & y).sum())
    chance = nx * ny / N
    ratio = shared / chance
    pct = 100 * shared / nx
    assert shared == exp_n and round(ratio) == exp_x, (key, shared, ratio)
    chance_all.add(round(chance))
    s = f"{src(fx, 'target_1.npy')} & {src(fy, 'target_1.npy')}"
    v.add(f"pos.ov.{key}.n", thousands(shared), source=s, note=f"units in both 1% masks ({fx}, {fy})")
    if key != "final.BC":
        v.add(f"pos.ov.{key}.x", f"{ratio:.0f}", source=s,
              note=f"shared / chance; chance = |x||y|/N = {chance:.2f}; ratio = {ratio:.2f}")
        v.add(f"pos.ov.{key}.pct", f"{pct:.0f}", source=s, note=f"shared units as % of one mask ({pct:.2f}%)")
assert chance_all == {53}, chance_all
v.add("pos.ov.chance", f"{n1 * n1 / N:.0f}", source=src("B_attr", "target_1.npy"),
      note=f"units two independent 1% masks share by chance: |x||y|/N = {n1 * n1 / N:.2f}")

# ---- 3. layer distribution: share of a mask's units in the last nine layers ----------------------------
EXPECT_LATE = {"A": 33, "B": 36, "C": 26}
for fam in ("A", "B", "C"):
    m = mask(f"{fam}_attr", "1")
    late = 100 * m[LATE].sum() / m.sum()
    assert round(late) == EXPECT_LATE[fam], (fam, late)
    v.add(f"pos.late.attr.{fam}", f"{late:.0f}", source=src(f"{fam}_attr", "target_1.npy"),
          note=f"% of the 1% mask's units in layers 20-28 of 28 (index 19-27) = {late:.2f}")
finals = []
for fam in ("A", "B", "C"):
    fm, size = MAIN[fam]["mask"], MAIN[fam]["size"].removesuffix(".0")
    m = mask(fm, size)
    finals.append((100 * m[LATE].sum() / m.sum(), fm, size))
late_max, fm, size = max(finals)
assert late_max < 1, finals
v.add("pos.late.final.max", f"{late_max:.1f}",
      source=" & ".join(src(f, f"target_{s}.npy") for _, f, s in finals),
      note="largest % of units in layers 20-28 over our three masks: "
           + ", ".join(f"{f} {s}% {x:.2f}" for x, f, s in finals))

v.add("pos.late.uniform", f"{100 * 9 / 28:.0f}", source="(constant)",
      note="% of units in the last nine of 28 layers if units were spread evenly = 100*9/28 = 32.14")

# ---- 4. our three masks: split-half stability and number of excluded units (Tab. masks) --------------
for fam in ("A", "B", "C"):
    fm = MAIN[fam]["mask"]
    info = json.loads((MASKS / fm / "masks.json").read_text())
    for size in ("1", "5"):
        f = info["fracs"][size]
        v.add(f"pos.sh.{fam}.{size}", f"{f['split_half_jaccard']:.2f}", source=src(fm, "masks.json"),
              note=f"fracs[{size}].split_half_jaccard = {f['split_half_jaccard']:.4f}: Jaccard index of the "
                   f"{size}% masks selected on two halves of the localization items")
        v.add(f"pos.shrnd.{fam}.{size}", f"{f['random_jaccard']:.2f}", source=src(fm, "masks.json"),
              note=f"fracs[{size}].random_jaccard = {f['random_jaccard']:.4f}: two independent layer-matched "
                   f"random masks of the same size")
    if fam in ("B", "C"):
        score = np.load(MASKS / fm / "score.npy")
        n_ex = int(np.isneginf(score).sum())
        assert score.size == N and n_ex > 0, (fm, score.shape, n_ex)
        v.add(f"pos.excl.{fam}.n", thousands(n_ex), source=src(fm, "score.npy"),
              note="units removed before ranking = entries of the score array equal to -inf")
        v.add(f"pos.excl.{fam}.pct", f"{100 * n_ex / N:.1f}", source=src(fm, "score.npy"),
              note=f"excluded units as % of all {N:,} gate neurons")

v.write()
for it in v.items:
    print(it[0], it[1])
