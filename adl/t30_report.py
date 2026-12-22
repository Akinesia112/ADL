"""T30 / T31: which sense does the answer follow when the face and the voice disagree, and does the order
of the two inputs matter?

T30, conflict clips (adl.conflict): for the intact model and under B_media_excl 1% and C_media_excl2 1%,
    F = share of answers equal to the emotion of the face, V = share equal to the emotion of the voice,
    N = share of "neutral" answers (six-option task), in percent;
    D = F - V for the intact model;
    dF, dV = target minus the mean of the three random masks, in points;
    A = dF(C) - dV(B): how much more the face covers for the voice than the voice for the face.
T31, audio before video: G(B), G(C) (points, positive = drop, as in adl.av_report) on the congruent task in
    both orders, G(B) - G(C), and G_af - G_vf on the same items; F, V, N on the conflict clips in both orders.
95% CIs: 2,000 draws over actors; every difference comes from the same draws.
The verdicts apply the rules in docs/test-plan.md "T30" and "T31".
    python -m adl.t30_report results/runs > results/runs/t30_report.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

from .av_report import paths
from .test_report import LIMIT, N_BOOT, unit

MASKS = {"B": ("B_media_excl", "1"), "C": ("C_media_excl2", "1")}
T30 = "t30_test"
T31 = "t31_test"


def preds(path):
    return {r["id"]: r["pred"] for r in map(json.loads, open(path))}


def both(item_id):
    """'cremad/1027_ITS_vANG_aDIS' -> ('ANG', 'DIS'): the emotion of the face and of the voice."""
    v, a = item_id.rsplit("_", 2)[1:]
    assert v[0] == "v" and a[0] == "a", item_id
    return v[1:], a[1:]


def boot(units, stat, rng):
    """stat(index array) -> dict of numbers. Returns (estimate, {key: (lo, hi)})."""
    uniq = np.unique(units)
    index = {u: np.flatnonzero(units == u) for u in uniq}
    est = stat(np.arange(len(units)))
    draws = [stat(np.concatenate([index[u] for u in rng.choice(uniq, len(uniq))])) for _ in range(N_BOOT)]
    return est, {k: tuple(np.percentile([d[k] for d in draws], [2.5, 97.5])) for k in est}


def fmt(est, ci, k):
    return f"{est[k]:+6.1f} [{ci[k][0]:+6.1f}, {ci[k][1]:+6.1f}]"


def load(runs, prefix, task):
    """{condition: [pred dict, ...]} with intact = [one], B and C = [target, random s0, s1, s2]; or None."""
    files = {"intact": [runs / f"{prefix}_baseline" / f"{task}.test.jsonl"],
             **{k: paths(runs, f"{prefix}_media", X, r, task) for k, (X, r) in MASKS.items()}}
    if not all(p.exists() for ps in files.values() for p in ps):
        return None
    return {k: [preds(p) for p in ps] for k, ps in files.items()}


def conflict(runs, prefix, task, rng, subset=None):
    """F, V, N per condition, D for the intact model, dF and dV per mask, and A. subset: keep these ids."""
    got = load(runs, prefix, task)
    if got is None:
        return None
    ids = sorted(set.intersection(*(set(p) for ps in got.values() for p in ps)))
    if subset is not None:
        ids = [i for i in ids if subset(i)]
    face = np.array([both(i)[0] for i in ids])
    voice = np.array([both(i)[1] for i in ids])
    units = np.array([unit(i) for i in ids])
    ans = {k: np.array([[p[i] or "invalid" for i in ids] for p in ps]) for k, ps in got.items()}
    is_f = {k: a == face for k, a in ans.items()}
    is_v = {k: a == voice for k, a in ans.items()}
    is_n = {k: a == "NEU" for k, a in ans.items()}

    def stat(sel):
        s = {}
        for k in ans:
            f, v, n = (100 * x[k][:, sel].mean(axis=1) for x in (is_f, is_v, is_n))
            s[f"F_{k}"], s[f"V_{k}"], s[f"N_{k}"] = f[0], v[0], n[0]
            if k != "intact":
                s[f"Fr_{k}"], s[f"Vr_{k}"], s[f"Nr_{k}"] = f[1:].mean(), v[1:].mean(), n[1:].mean()
                s[f"dF_{k}"], s[f"dV_{k}"], s[f"dN_{k}"] = f[0] - f[1:].mean(), v[0] - v[1:].mean(), n[0] - n[1:].mean()
        s["D"] = s["F_intact"] - s["V_intact"]
        s["A"] = s["dF_C"] - s["dV_B"]
        return s

    est, ci = boot(units, stat, rng)
    return {"n": len(ids), "units": len(np.unique(units)), "est": est, "ci": ci}


def show_conflict(title, res):
    print(f"== {title}")
    if res is None:
        print("  runs missing")
        return
    e, c = res["est"], res["ci"]
    print(f"  n={res['n']}, {res['units']} actors. Share of answers (%): follows face F / follows voice V / neutral N")
    print(f"    intact            F {e['F_intact']:5.1f}  V {e['V_intact']:5.1f}  N {e['N_intact']:5.1f}")
    for k in MASKS:
        print(f"    {k} 1% target       F {e[f'F_{k}']:5.1f}  V {e[f'V_{k}']:5.1f}  N {e[f'N_{k}']:5.1f}"
              f"    3 random: F {e[f'Fr_{k}']:5.1f}  V {e[f'Vr_{k}']:5.1f}  N {e[f'Nr_{k}']:5.1f}")
    print(f"  D = F - V, intact          {fmt(e, c, 'D')}")
    for k in MASKS:
        print(f"  {k}: dF {fmt(e, c, f'dF_{k}')}   dV {fmt(e, c, f'dV_{k}')}   dN {fmt(e, c, f'dN_{k}')}")
    print(f"  A = dF(C) - dV(B)          {fmt(e, c, 'A')}")


def verdict_t30(res):
    """The T30 rules (docs/test-plan.md), on conflict_emotion5."""
    e, c = res["est"], res["ci"]
    out = []
    own = {"B": ("dF_B", "臉"), "C": ("dV_C", "聲音")}
    other = {"B": ("dV_B", "臉壞了，答案改跟聲音"), "C": ("dF_C", "聲音壞了，答案改跟臉")}
    for k in MASKS:
        key, side = own[k]
        ok = e[key] <= -LIMIT and c[key][1] < 0
        out.append(f"1 {k}：跟著{side}的答案{'有' if ok else '沒有'}達到門檻（{fmt(e, c, key)}）"
                   + ("" if ok else "，這個遮罩不下結論"))
        if ok:
            key2, text = other[k]
            moved = e[key2] >= LIMIT and c[key2][0] > 0
            share = 100 * e[key2] / -e[key]
            out.append(f"2 {k}：{text if moved else '沒有改靠另一邊'}（{fmt(e, c, key2)}；改靠比例 {share:.0f}%，只描述）")
    lo, hi = c["A"]
    if e["A"] > 0 and lo > 0:
        out.append("3 不對稱成立：臉補聲音比聲音補臉多。")
    elif e["A"] < 0 and hi < 0:
        out.append("3 方向相反：聲音補臉比臉補聲音多，論文要改寫。")
    else:
        out.append("3 衝突題沒有顯示不對稱（A 的區間包含 0），論文 5.4 節要改弱。")
    lo, hi = c["D"]
    out.append("4 原模型" + ("偏臉" if lo > 0 else "偏聲音" if hi < 0 else "沒有明顯偏向哪一邊") + "（只描述）。")
    return out


def order(runs, rng):
    """T31: G(B), G(C) on the congruent task, video first (av_emotion) and audio first (av_emotion_af)."""
    got = {o: load(runs, T31, t) for o, t in (("vf", "av_emotion"), ("af", "av_emotion_af"))}
    if any(g is None for g in got.values()):
        return None
    ids = sorted(set.intersection(*(set(p) for g in got.values() for ps in g.values() for p in ps)))
    label = np.array([i.rsplit("_", 2)[1] for i in ids])     # cremad/<actor>_<sentence>_<emotion>_<level>
    units = np.array([unit(i) for i in ids])
    ok = {o: {k: np.array([[p[i] == l for i, l in zip(ids, label)] for p in ps]) for k, ps in g.items()}
          for o, g in got.items()}
    neu = {o: np.array([got[o]["intact"][0][i] == "NEU" for i in ids]) for o in got}

    def stat(sel):
        s = {}
        for o in ok:
            s[f"acc_{o}"] = 100 * ok[o]["intact"][0, sel].mean()
            s[f"neu_{o}"] = 100 * neu[o][sel].mean()
            for k in MASKS:
                s[f"G_{k}_{o}"] = 100 * (ok[o][k][1:, sel].mean() - ok[o][k][0, sel].mean())
            s[f"asym_{o}"] = s[f"G_B_{o}"] - s[f"G_C_{o}"]
        for k in MASKS:
            s[f"dG_{k}"] = s[f"G_{k}_af"] - s[f"G_{k}_vf"]
        s["d_acc"] = s["acc_af"] - s["acc_vf"]
        return s

    est, ci = boot(units, stat, rng)
    return {"n": len(ids), "units": len(np.unique(units)), "est": est, "ci": ci}


def verdict_t31(res):
    e, c = res["est"], res["ci"]
    b_hurts = e["G_B_af"] >= LIMIT and c["G_B_af"][0] > 0
    lo, hi = c["asym_af"]
    if b_hurts and e["asym_af"] > 0 and lo > 0:
        return "1 不對稱和順序無關：先聲音時關 B 仍掉分，而且掉得比關 C 多。"
    if e["asym_af"] < 0 and hi < 0:
        return "2 不對稱跟著順序反過來：先聲音時關 C 掉得比關 B 多，論文要改寫。"
    if lo <= 0 <= hi:
        return "3 先聲音時不對稱消失（G(B) − G(C) 的區間包含 0），論文要寫明只在先影片時成立。"
    return "4 不符合 1 到 3，照實描述。"


def main(runs):
    runs = Path(runs)
    rng = lambda: np.random.default_rng(0)
    no_neutral = lambda i: "NEU" not in both(i)
    print("# T30 conflict clips (video first)")
    five = conflict(runs, T30, "conflict_emotion5", rng())
    show_conflict("conflict_emotion5: five options, no neutral (primary)", five)
    if five:
        for line in verdict_t30(five):
            print("  verdict: " + line)
    show_conflict("conflict_emotion: six options, the 400 items without a neutral face or voice (described)",
                  conflict(runs, T30, "conflict_emotion", rng(), no_neutral))
    show_conflict("conflict_emotion: six options, all 600 items (described)",
                  conflict(runs, T30, "conflict_emotion", rng()))
    show_conflict("conflict_emotion: six options, neutral face + emotional voice (described)",
                  conflict(runs, T30, "conflict_emotion", rng(), lambda i: both(i)[0] == "NEU"))
    show_conflict("conflict_emotion: six options, emotional face + neutral voice (described)",
                  conflict(runs, T30, "conflict_emotion", rng(), lambda i: both(i)[1] == "NEU"))
    print("\n# T31 audio before video")
    res = order(runs, rng())
    if res is None:
        print("== congruent clips: runs missing")
    else:
        e, c = res["est"], res["ci"]
        print(f"== congruent clips (av_emotion / av_emotion_af), n={res['n']}, {res['units']} actors")
        for o, name in (("vf", "video first"), ("af", "audio first")):
            print(f"  {name}: intact accuracy {e[f'acc_{o}']:.1f}% (answers NEU {e[f'neu_{o}']:.0f}%)   "
                  f"G(B) {fmt(e, c, f'G_B_{o}')}   G(C) {fmt(e, c, f'G_C_{o}')}   "
                  f"G(B) - G(C) {fmt(e, c, f'asym_{o}')}")
        print(f"  audio first minus video first: intact accuracy {fmt(e, c, 'd_acc')}   "
              f"G(B) {fmt(e, c, 'dG_B')}   G(C) {fmt(e, c, 'dG_C')}")
        print("  verdict: " + verdict_t31(res))
    show_conflict("conflict_emotion_af: six options, audio first, the 400 items without neutral (described)",
                  conflict(runs, T31, "conflict_emotion_af", rng(), no_neutral))
    show_conflict("conflict_emotion_af: six options, audio first, all 600 items (described)",
                  conflict(runs, T31, "conflict_emotion_af", rng()))


if __name__ == "__main__":
    main(*sys.argv[1:])
