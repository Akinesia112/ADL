"""T30 / T31: which sense does the answer follow when the face and the voice disagree, and does the order
of the two inputs matter?

T30, conflict clips (adl.conflict): for the intact model and under B_media_excl 1% and C_media_excl2 1%,
    F = share of answers equal to the emotion of the face, V = share equal to the emotion of the voice,
    N = share of "neutral" answers (six-option task), O = another emotion, X = invalid, in percent;
    M = mean of (logit of the face's option - logit of the voice's option);
    D = F - V for the intact model;
    dF, dV, ... = target minus the mean of the three random masks, in points;
    r_B = dV(B) / -dF(B) and r_C = dF(C) / -dV(C): the share of the lost answers that move to the other sense;
    rho = r_C - r_B: how much more the face covers for the voice than the voice for the face (the rule);
    A = dF(C) - dV(B): the same in points (described only; it depends on how much each lesion removes).
T31, audio before video: G(B), G(C) (points, positive = drop, as in adl.av_report) on the congruent task in
    both orders, G(B) - G(C), and G_af - G_vf on the same items; F, V, N on the conflict clips in both orders.
95% CIs: 2,000 draws over actors; every difference comes from the same draws.
The verdicts apply the rules in docs/test-plan.md "T30" and "T31".
    python -m adl.t30_report results/runs > results/runs/t30_report.txt
Also writes results/runs/t30_report.json: every estimate and interval printed here, by section, at full
precision (read by paper/scripts/make_vals_t30.py).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

from .av_report import paths
from .test_report import LIMIT, N_BOOT, unit

MASKS = {"B": ("B_media_excl", "1"), "C": ("C_media_excl2", "1")}
T30 = "t30_test"
T31 = "t31_test"


GPUS = set()
SAVED = {}   # section key -> what was printed, for t30_report.json


def preds(path, margin=False):
    """{id: pred}, or with margin {id: (pred, option logits or None)}. Notes the card of every record."""
    out = {}
    for r in map(json.loads, open(path)):
        GPUS.add(r.get("gpu", "not recorded"))
        out[r["id"]] = (r["pred"], r.get("option_logits")) if margin else r["pred"]
    return out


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
    # a ratio is nan in a draw whose denominator has the wrong sign; such draws are left out and counted
    ci = {k: tuple(np.nanpercentile([d[k] for d in draws], [2.5, 97.5])) for k in est}
    ci["nan_draws"] = {k: int(np.isnan([d[k] for d in draws]).sum()) for k in est}
    return est, ci


def fmt(est, ci, k):
    return f"{est[k]:+6.1f} [{ci[k][0]:+6.1f}, {ci[k][1]:+6.1f}]"


def load(runs, prefix, task):
    """{condition: [pred dict, ...]} with intact = [one], B and C = [target, random s0, s1, s2]; or None."""
    files = {"intact": [runs / f"{prefix}_baseline" / f"{task}.test.jsonl"],
             **{k: paths(runs, f"{prefix}_media", X, r, task) for k, (X, r) in MASKS.items()}}
    if not all(p.exists() for ps in files.values() for p in ps):
        return None
    return {k: [preds(p, margin=True) for p in ps] for k, ps in files.items()}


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
    ans = {k: np.array([[p[i][0] or "invalid" for i in ids] for p in ps]) for k, ps in got.items()}
    # logit of the face's option minus logit of the voice's option; nan where the logits are missing
    marg = {k: np.array([[(p[i][1][f] - p[i][1][v]) if p[i][1] else np.nan for i, f, v in zip(ids, face, voice)]
                         for p in ps]) for k, ps in got.items()}
    kinds = {"F": lambda a: a == face, "V": lambda a: a == voice,
             "N": lambda a: (a == "NEU") & (face != "NEU") & (voice != "NEU"), "X": lambda a: a == "invalid"}
    is_ = {c: {k: fn(a) for k, a in ans.items()} for c, fn in kinds.items()}
    is_["O"] = {k: ~(is_["F"][k] | is_["V"][k] | is_["N"][k] | is_["X"][k]) for k in ans}

    def stat(sel):
        s = {}
        for k in ans:
            share = {c: 100 * is_[c][k][:, sel].mean(axis=1) for c in is_}
            share["M"] = np.nanmean(marg[k][:, sel], axis=1)
            for c, x in share.items():
                s[f"{c}_{k}"] = x[0]
                if k != "intact":
                    s[f"{c}r_{k}"] = x[1:].mean()
                    s[f"d{c}_{k}"] = x[0] - x[1:].mean()
        s["D"] = s["F_intact"] - s["V_intact"]
        s["A"] = s["dF_C"] - s["dV_B"]
        s["r_B"] = s["dV_B"] / -s["dF_B"] if s["dF_B"] < 0 else np.nan
        s["r_C"] = s["dF_C"] / -s["dV_C"] if s["dV_C"] < 0 else np.nan
        s["rho"] = s["r_C"] - s["r_B"]
        return s

    est, ci = boot(units, stat, rng)
    return {"n": len(ids), "units": len(np.unique(units)), "est": est, "ci": ci}


def show_conflict(key, title, res):
    print(f"== {title}")
    if res is None:
        print("  runs missing")
        return
    SAVED[key] = {"title": title, **res}
    e, c = res["est"], res["ci"]
    print(f"  n={res['n']}, {res['units']} actors. Share of answers (%): face F / voice V / neutral N / "
          "other emotion O / invalid X; M = mean logit(face option) - logit(voice option)")
    row = lambda tag: "  ".join(f"{x} {e[f'{x}{tag}']:5.1f}" for x in "FVNOX") + f"  M {e[f'M{tag}']:+5.2f}"
    print(f"    intact        {row('_intact')}")
    for k in MASKS:
        print(f"    {k} 1% target   {row(f'_{k}')}")
        print(f"    {k} 3 random    {row(f'r_{k}')}")
    print(f"  D = F - V, intact          {fmt(e, c, 'D')}")
    for k in MASKS:
        print(f"  {k}: dF {fmt(e, c, f'dF_{k}')}   dV {fmt(e, c, f'dV_{k}')}   dN {fmt(e, c, f'dN_{k}')}   "
              f"dO {fmt(e, c, f'dO_{k}')}   dM {e[f'dM_{k}']:+5.2f} [{c[f'dM_{k}'][0]:+5.2f}, {c[f'dM_{k}'][1]:+5.2f}]")
    ratio = lambda k: f"{100 * e[k]:+5.0f}% [{100 * c[k][0]:+5.0f}%, {100 * c[k][1]:+5.0f}%]"
    print(f"  moved to the other sense: r_B = dV(B)/-dF(B) {ratio('r_B')}   r_C = dF(C)/-dV(C) {ratio('r_C')}")
    print(f"  rho = r_C - r_B            {ratio('rho')}   ({c['nan_draws']['rho']} of {N_BOOT} draws left out)")
    print(f"  A = dF(C) - dV(B)          {fmt(e, c, 'A')}  (described only)")


def verdict_t30(res):
    """The T30 rules (docs/test-plan.md), on conflict_emotion5."""
    e, c = res["est"], res["ci"]
    out = []
    own = {"B": ("dF_B", "臉"), "C": ("dV_C", "聲音")}
    other = {"B": ("dV_B", "臉壞了，答案改跟聲音"), "C": ("dF_C", "聲音壞了，答案改跟臉")}
    passed = {}
    for k in MASKS:
        key, side = own[k]
        ok = passed[k] = e[key] <= -LIMIT and c[key][1] < 0
        out.append(f"1 {k}：跟著{side}的答案{'有' if ok else '沒有'}達到門檻（{fmt(e, c, key)}）"
                   + ("" if ok else "，這個遮罩不下結論"))
        if ok:
            key2, text = other[k]
            moved = e[key2] >= LIMIT and c[key2][0] > 0
            share = 100 * e[key2] / -e[key]
            out.append(f"2 {k}：{text if moved else '沒有改靠另一邊'}（{fmt(e, c, key2)}；改靠比例 {share:.0f}%，只描述）")
    lo, hi = c["rho"]
    if not all(passed.values()):
        out.append("3 不下結論：第 1 條沒有對 B 和 C 都成立。")
    elif e["rho"] > 0 and lo > 0:
        out.append("3 不對稱成立：臉補聲音比聲音補臉多（ρ > 0，下界 > 0）。")
    elif e["rho"] < 0 and hi < 0:
        out.append("3 方向相反：聲音補臉比臉補聲音多，論文要改寫。")
    else:
        out.append("3 衝突題沒有顯示不對稱（ρ 的區間包含 0），論文 5.4 節要改弱。")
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
    ok = {o: {k: np.array([[p[i][0] == l for i, l in zip(ids, label)] for p in ps]) for k, ps in g.items()}
          for o, g in got.items()}
    neu = {o: np.array([got[o]["intact"][0][i][0] == "NEU" for i in ids]) for o in got}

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
    if not (e["G_B_vf"] >= LIMIT and c["G_B_vf"][0] > 0 and c["asym_vf"][0] > 0):
        return "0 不下結論：同一張卡上先影片的不對稱沒有重現，T31 只描述。"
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
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-nan margins in runs without option logits
    rng = lambda: np.random.default_rng(0)
    no_neutral = lambda i: "NEU" not in both(i)
    print("# T30 conflict clips (video first)")
    five = conflict(runs, T30, "conflict_emotion5", rng())
    show_conflict("t30.five", "conflict_emotion5: five options, no neutral (primary)", five)
    if five:
        SAVED["t30.verdict"] = verdict_t30(five)
        for line in SAVED["t30.verdict"]:
            print("  verdict: " + line)
    show_conflict("t30.six400", "conflict_emotion: six options, the 400 items without a neutral face or voice (described)",
                  conflict(runs, T30, "conflict_emotion", rng(), no_neutral))
    show_conflict("t30.six600", "conflict_emotion: six options, all 600 items (described)",
                  conflict(runs, T30, "conflict_emotion", rng()))
    show_conflict("t30.neuface", "conflict_emotion: six options, neutral face + emotional voice (described; here F is the "
                  "neutral answer, so dF must not be read as following the face)",
                  conflict(runs, T30, "conflict_emotion", rng(), lambda i: both(i)[0] == "NEU"))
    show_conflict("t30.neuvoice", "conflict_emotion: six options, emotional face + neutral voice (described; here V is the "
                  "neutral answer, so dV must not be read as following the voice)",
                  conflict(runs, T30, "conflict_emotion", rng(), lambda i: both(i)[1] == "NEU"))
    alone = {s: runs / f"{T30}_baseline" / f"conflict_{s}_only.test.jsonl" for s in ("face", "voice")}
    if all(p.exists() for p in alone.values()):
        got = {s: preds(p) for s, p in alone.items()}
        hit = {s: {i for i, p in got[s].items() if p == both(i)[0 if s == "face" else 1]} for s in got}
        n = len(got["face"])
        SAVED["t30.alone"] = {"n": n, "face": 100 * len(hit["face"]) / n, "voice": 100 * len(hit["voice"]) / n,
                              "both": 100 * len(hit["face"] & hit["voice"]) / n}
        print(f"== each clip alone, intact model, {n} items: face clip recognised {100 * len(hit['face']) / n:.1f}%, "
              f"voice clip recognised {100 * len(hit['voice']) / len(got['voice']):.1f}%, "
              f"both {100 * len(hit['face'] & hit['voice']) / n:.1f}%")
        ids4 = [i for i in got["face"] if no_neutral(i)]
        SAVED["t30.alone400"] = {"n": len(ids4), "face": 100 * len(hit["face"] & set(ids4)) / len(ids4),
                                 "voice": 100 * len(hit["voice"] & set(ids4)) / len(ids4),
                                 "both": 100 * len(hit["face"] & hit["voice"] & set(ids4)) / len(ids4)}
        print("   the {n} items without a neutral face or voice: face clip {face:.1f}%, voice clip {voice:.1f}%, "
              "both {both:.1f}%".format(**SAVED["t30.alone400"]))
        known = lambda i: i in hit["face"] and i in hit["voice"]
        show_conflict("t30.five.known", "conflict_emotion5: items whose face clip and voice clip are both recognised alone (described)",
                      conflict(runs, T30, "conflict_emotion5", rng(), known))
        show_conflict("t30.six400.known", "conflict_emotion: six options, items without neutral whose two clips are both recognised "
                      "alone (described)",
                      conflict(runs, T30, "conflict_emotion", rng(), lambda i: known(i) and no_neutral(i)))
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
        SAVED["t31.order"], SAVED["t31.verdict"] = res, verdict_t31(res)
    show_conflict("t31.six400", "conflict_emotion_af: six options, audio first, the 400 items without neutral (described)",
                  conflict(runs, T31, "conflict_emotion_af", rng(), no_neutral))
    show_conflict("t31.six600", "conflict_emotion_af: six options, audio first, all 600 items (described)",
                  conflict(runs, T31, "conflict_emotion_af", rng()))
    print(f"\ncards used: {sorted(GPUS)}" + ("" if len(GPUS) == 1 else "  (more than one: paired comparisons mix cards)"))
    SAVED["cards"] = sorted(GPUS)
    (runs / "t30_report.json").write_text(json.dumps(plain(SAVED), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def plain(x):
    """JSON types only; nan becomes null."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 6)
    return int(x) if isinstance(x, np.integer) else x


if __name__ == "__main__":
    main(*sys.argv[1:])
