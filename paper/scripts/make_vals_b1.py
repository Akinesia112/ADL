r"""Named values for prose from the offline Face-1% analysis (and Face-5%, Voice-1% beside it).

Reads paper/analysis/{b1_auc.json, b1_bias.json, per_emotion.csv} (make_a_offline_b1.py).
Writes tables/vals_b1.tex and tables/vals_b1.prov.csv via adlpaper.Vals("b1"); the prov 'line'
column holds the JSON path or CSV key of each value.

Keys: <lesion>.<task>.<quantity>, lesion b1 = Face 1%, b5 = Face 5%, c1 = Voice 1%; task face | voice.
AUROC values as 0.636, Delta AUROC in AUROC units (-0.089); rates and recalls in percent, one decimal,
without the % sign; Delta = target - mean random (negative = worse), intervals 95% actor bootstrap.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adlpaper import PAPER, Vals, fmt_ci, num, signed  # noqa: E402

AN = PAPER / "analysis"
LABELS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
TASK = {"face": "face_emotion", "voice": "voice_emotion"}
ARMS = ("intact", "target", "random")


def main():
    auc = json.loads((AN / "b1_auc.json").read_text())
    bias = json.loads((AN / "b1_bias.json").read_text())
    with open(AN / "per_emotion.csv", encoding="utf-8") as fh:
        rec = {(r["lesion"], r["task"], r["emotion"], r["condition"]): r for r in csv.DictReader(fh)}
    v = Vals("b1")
    src_auc, src_bias, src_rec = (f"paper/analysis/{n}" for n in ("b1_auc.json", "b1_bias.json", "per_emotion.csv"))
    for les in ("b1", "b5", "c1"):
        for t, task in TASK.items():
            k = f"{les}.{t}"
            # A. macro and per-class AUROC (stored x100 in b1_auc.json)
            a = auc["auroc"][les][task]
            for metric, name in [("macro_auc", "auc")] + [(e, f"auc.{e}") for e in LABELS]:
                m = a[metric]
                path = f"auroc.{les}.{task}.{metric}"
                for arm in ARMS:
                    v.add(f"{k}.{name}.{arm}", num(m[arm] / 100, 3), f"{path}.{arm}", src_auc)
                d = "dauc" if metric == "macro_auc" else f"dauc.{metric}"
                v.add(f"{k}.{d}", signed(m["delta"] / 100, 3), f"{path}.delta", src_auc)
                v.add(f"{k}.{d}.ci", fmt_ci(*(c / 100 for c in m["delta_ci"]), 3), f"{path}.delta_ci", src_auc)
            for arm in ARMS:  # generated answers "neutral" (intact = original baseline run)
                v.add(f"{k}.neutral.{arm}", num(a["neutral"][arm], 1), f"auroc.{les}.{task}.neutral.{arm}", src_auc)
            v.add(f"{k}.dneutral", signed(a["neutral"]["delta"], 1), f"auroc.{les}.{task}.neutral.delta", src_auc)
            v.add(f"{k}.dneutral.ci", fmt_ci(*a["neutral"]["delta_ci"], 1), f"auroc.{les}.{task}.neutral.delta_ci",
                  src_auc)
            # D. five-way without neutral (AUROC from adl.nonneutral, 0-1; forced-choice accuracy, 0-1)
            f5 = auc["five_way"][les][task]
            u = f5["auroc"]
            path = f"five_way.{les}.{task}.auroc"
            v.add(f"{k}.five.auc.intact", num(u["intact"], 3), f"{path}.intact", src_auc)
            v.add(f"{k}.five.auc.target", num(u["target"], 3), f"{path}.target", src_auc)
            v.add(f"{k}.five.auc.random", num(sum(u["random"]) / 3, 3), f"{path}.random (mean)", src_auc)
            v.add(f"{k}.five.dauc", signed(u["delta"], 3), f"{path}.delta", src_auc)
            v.add(f"{k}.five.dauc.ci", fmt_ci(*u["ci"], 3), f"{path}.ci", src_auc)
            fc = f5["forced_choice_accuracy"]
            path = f"five_way.{les}.{task}.forced_choice_accuracy"
            for arm in ARMS:
                v.add(f"{k}.five.acc.{arm}", num(100 * fc[arm], 1), f"{path}.{arm}", src_auc)
            v.add(f"{k}.five.dacc", signed(100 * fc["delta"], 1), f"{path}.delta", src_auc)
            v.add(f"{k}.five.dacc.ci", fmt_ci(*(100 * c for c in fc["delta_ci"]), 1), f"{path}.delta_ci", src_auc)
            # B. cross-fitted neutral-bias correction (constrained first-step choice, 0-1)
            b = bias[les][task]
            for arm in ARMS:
                p = f"{les}.{task}.{arm}"
                v.add(f"{k}.cf.acc.{arm}", num(100 * b[arm]["acc"], 1), f"{p}.acc", src_bias)
                v.add(f"{k}.cf.adj.{arm}", num(100 * b[arm]["adjusted"], 1), f"{p}.adjusted", src_bias)
                v.add(f"{k}.cf.neutral.adj.{arm}", num(100 * b[arm]["adjusted_neutral"], 1), f"{p}.adjusted_neutral",
                      src_bias)
                v.add(f"{k}.cf.gain.{arm}", signed(100 * b[arm]["gain"], 1), f"{p}.gain", src_bias)
                v.add(f"{k}.cf.gain.{arm}.ci", fmt_ci(*(100 * c for c in b[arm]["gain_ci"]), 1), f"{p}.gain_ci",
                      src_bias)
            for gap, name in (("gap_raw", "gap.raw"), ("gap_adjusted", "gap.adj")):
                v.add(f"{k}.cf.{name}", signed(100 * b[gap], 1), f"{les}.{task}.{gap}", src_bias)
                v.add(f"{k}.cf.{name}.ci", fmt_ci(*(100 * c for c in b[f"{gap}_ci"]), 1), f"{les}.{task}.{gap}_ci",
                      src_bias)
            # C. per-emotion recall (percent)
            for e in LABELS:
                for arm, cond in (("intact", "intact"), ("target", "target"), ("random", "random_mean")):
                    v.add(f"{k}.recall.{e}.{arm}", num(float(rec[les, task, e, cond]["recall_pct"]), 1),
                          f"{les},{task},{e},{cond}", src_rec)
                r = rec[les, task, e, "delta"]
                v.add(f"{k}.drecall.{e}", signed(float(r["recall_pct"]), 1), f"{les},{task},{e},delta", src_rec)
                v.add(f"{k}.drecall.{e}.ci", fmt_ci(float(r["ci_lo"]), float(r["ci_hi"]), 1),
                      f"{les},{task},{e},delta", src_rec)
    v.write()
    print(f"wrote tables/vals_b1.tex ({len(v.items)} values)")


if __name__ == "__main__":
    main()
