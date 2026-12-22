"""Conflict clips and input order, \\val{t30.*} and \\val{t31.*}.

    python3 paper/scripts/make_vals_t30.py   ->  paper/tables/vals_t30.tex, vals_t30.prov.csv

Source: results/runs/t30_report.json, written by `python -m adl.t30_report results/runs` together with
results/runs/t30_report.txt. The "line" column of the provenance file holds the JSON path of each value
(section / est or ci / key). The rules these experiments are judged by are in docs/test-plan.md, "T30"
and "T31"; both were fixed before any lesion result.

Conflict clips (T30): the video of one CREMA-D clip with the audio of another clip of the same actor and
sentence that carries a different emotion. F, V, O = share of answers (%) equal to the emotion of the
face, of the voice, or to another emotion. dF, dV = target lesion minus the mean of three random lesions,
in points (already the paper's sign: negative = fewer such answers). r_B = dV/-dF under the Face lesion,
r_C = dF/-dV under the Voice lesion: the share of the lost answers that move to the other sense.
Input order (T31): the report prints G (positive = drop); the paper prints Delta = -G with the interval
flipped, as everywhere else.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import REPO, Vals, fmt_ci, num, signed  # noqa: E402

SRC = "results/runs/t30_report.json"
data = json.loads((REPO / SRC).read_text(encoding="utf-8"))
v = Vals("t30")


def put(key, text, path, note=""):
    v.add(key, text, path, source=SRC, note=note)


def share(key, sec, k):
    put(key, f"{data[sec]['est'][k]:.1f}", f"{sec}/est/{k}")


def diff(key, sec, k, flip=False, note=""):
    """Point estimate and 95% interval in points; flip turns the report's G into the paper's Delta."""
    e, (lo, hi) = data[sec]["est"][k], data[sec]["ci"][k]
    if flip:
        e, lo, hi = -e, -hi, -lo
    put(f"{key}.d", signed(e), f"{sec}/est/{k}", note)
    put(f"{key}.ci", fmt_ci(lo, hi), f"{sec}/ci/{k}", note)


def ratio(key, sec, k):
    """A share of the lost answers, in percent without decimals. Not written where it is undefined: the
    lesion does not reduce the answers that follow its own sense, in the estimate or in over 1% of the draws."""
    e, (lo, hi) = data[sec]["est"][k], data[sec]["ci"][k]
    if e is None or data[sec]["ci"]["nan_draws"][k] > 20:
        return
    put(f"{key}.d", num(100 * e, 0), f"{sec}/est/{k}")
    put(f"{key}.ci", fmt_ci(100 * lo, 100 * hi, 0), f"{sec}/ci/{k}")


def conflict(prefix, sec):
    """One conflict-clip analysis: shares per condition, shifts per lesion, and the two ratios."""
    if sec not in data:
        return False
    put(f"{prefix}.n", str(data[sec]["n"]), f"{sec}/n")
    put(f"{prefix}.actors", str(data[sec]["units"]), f"{sec}/units")
    for c in "FVNO":
        share(f"{prefix}.{c}.intact", sec, f"{c}_intact")
    diff(f"{prefix}.D", sec, "D", note="F - V, intact model")
    for m in "BC":
        for c in "FVNO":
            share(f"{prefix}.{m}.{c}.t", sec, f"{c}_{m}")
            share(f"{prefix}.{m}.{c}.r", sec, f"{c}r_{m}")
            diff(f"{prefix}.{m}.d{c}", sec, f"d{c}_{m}")
    ratio(f"{prefix}.rB", sec, "r_B")
    ratio(f"{prefix}.rC", sec, "r_C")
    ratio(f"{prefix}.rho", sec, "rho")
    return True


# ---- T30: conflict clips, video first ------------------------------------------------------------------
assert conflict("t30", "t30.five"), "the primary analysis (five options) is missing"
conflict("t30.six", "t30.six400")          # six options, the 400 items without a neutral face or voice
conflict("t30.all", "t30.six600")          # six options, all 600 items: the items of the single-clip control
conflict("t30.known", "t30.five.known")    # items whose two clips are each recognised alone
for key, sec in (("t30.alone", "t30.alone"), ("t30.alone4", "t30.alone400")):
    for k in ("face", "voice", "both"):       # six options; all 600 items, and the 400 without neutral
        put(f"{key}.{k}", f"{data[sec][k]:.1f}", f"{sec}/{k}",
            "intact model on the two clips of a conflict item, each alone")
# Largest share of invalid answers in any condition of the two analyses in tab_app_conflict.
x, path = max((data[s]["est"][k], f"{s}/est/{k}") for s in ("t30.five", "t30.six400")
              for k in ("X_intact", "X_B", "Xr_B", "X_C", "Xr_C"))
put("t30.X.max", f"{x:.1f}", path, "largest share of invalid answers, five and six options")
e, c = data["t30.five"]["est"], data["t30.five"]["ci"]
# What the text states about the rules (docs/test-plan.md, "T30"), checked here so that a changed result
# stops the build. Rule 1 holds for the Face lesion and not for the Voice lesion; rule 2: the answers that
# follow the voice rise by less than 5 points under the Face lesion; the intact model favours the face.
assert e["dF_B"] <= -5 and c["dF_B"][1] < 0
assert not (e["dV_C"] <= -5 and c["dV_C"][1] < 0)
assert not (e["dV_B"] >= 5 and c["dV_B"][0] > 0)
assert c["D"][0] > 0

# ---- T31: audio before video ---------------------------------------------------------------------------
if "t31.order" in data:
    sec = "t31.order"
    put("t31.n", str(data[sec]["n"]), f"{sec}/n")
    for o in ("vf", "af"):
        share(f"t31.{o}.acc", sec, f"acc_{o}")
        for m in "BC":
            diff(f"t31.{o}.{m}", sec, f"G_{m}_{o}", flip=True, note="Delta = -G")
        diff(f"t31.{o}.asym", sec, f"asym_{o}", flip=True, note="Delta(Face) - Delta(Voice) = -(G(B) - G(C))")
    for m in "BC":
        diff(f"t31.shift.{m}", sec, f"dG_{m}", flip=True, note="Delta audio first - Delta video first")
    diff("t31.shift.acc", sec, "d_acc", note="intact accuracy, audio first - video first")
    conflict("t31.six", "t31.six400")      # conflict clips with the audio first, six options, no neutral

put("t30.cards", ", ".join(x.replace("NVIDIA ", "") for x in data["cards"]), "cards")
v.write()
for it in v.items:
    print(it[0], it[1])
