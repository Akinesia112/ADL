"""T11 (B), T12 (A) and T13 (A_spec, every T8 task) numbers in one place (docs/test-plan.md).
    python -m adl.t11_report results/runs [val|test] [B|A|A13]
1. Mask facts: split-half Jaccard, layers, where the attribution comes from (before / in / after the media).
2. G with actor- or image-bootstrap CIs (pre-registered) and seed-resampled CIs, per mask family and size.
3. Bias-robust G_AUROC on every task whose runs saved option scores.
4. How the attribution masks relate to the original t-test masks, and first-order predicted drops.
5. The pre-registered verdicts.
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import logit_report
from .test_report import cell

SIZES = ["1", "5"]
# family -> (run prefix, sizes). The original masks: B and C were run on val with 3 seeds in T10
# at 5% only; on test, B and C read the T10 reruns that saved option logits (same answers as T8).
# A was run on val with one seed only (T7), so it has no val row here; its test row is T8's.
STUDIES = {
    "B": {"tasks": ["face_emotion", "voice_emotion", "scene"],
          "val": {"B": ("t10_val", ["5"]), "C": ("t10_val", ["5"]), "B_attr": ("t11_val", SIZES),
                  "C_attr": ("t11_val", SIZES), "B_last_desc": ("t11_val", SIZES),
                  "B_last_task": ("t11_val", SIZES), "B_spec": ("t11_val", SIZES), "C_spec": ("t11_val", SIZES)},
          "test": {"B": ("logit_test", ["5"]), "C": ("logit_test", ["5"]), "B_attr": ("t11_test", SIZES)},
          "masks": ["B_attr", "C_attr", "B_last_desc", "B_last_task", "B_spec", "C_spec"],
          "pairs": [("B_attr", "B"), ("C_attr", "C"), ("B_attr", "C_attr"), ("B_last_task", "B_attr")],
          "ranks": [("B_attr", "B"), ("C_attr", "C")],
          "scores": [("face", "B_attr"), ("voice", "C_attr")],
          "first_order": ["B", "B_modal", "B_resid", "C", "B_attr", "C_attr", "B_last_desc", "B_last_task",
                          "B_spec", "C_spec"]},
    "A": {"tasks": ["scene", "object", "face_emotion", "voice_emotion"],
          "val": {"A_attr": ("t11_val", SIZES), "A_last_desc": ("t11_val", SIZES), "A_spec": ("t11_val", SIZES)},
          "test": {"A": ("test", ["5"]), "A_attr": ("t11_test", SIZES), "A_spec": ("t11_test", SIZES),
                   "A_last_desc": ("t11_test", SIZES)},
          "masks": ["A_attr", "A_last_desc", "A_spec"],
          "pairs": [("A_attr", "A"), ("A_spec", "A_attr"), ("A_last_desc", "A_attr"), ("A_attr", "B_attr"),
                    ("A_attr", "C_attr")],
          "ranks": [("A_attr", "A")],
          "scores": [("scene", "A_attr"), ("face", "B_attr")],
          "first_order": ["A", "A_attr", "A_last_desc", "A_spec", "B_attr"]},
    # T13: A_spec 1% on every T8 task. A prefix may be a dict task -> prefix ("*" = the rest):
    # the two emotion tasks were run in T12.
    "A13": {"tasks": ["scene", "object", "face_emotion", "voice_emotion", "face_sex", "voice_sex",
                      "voice_sentence", "face_age", "voice_age"],
            "test": {"A_spec": ({"*": "t13_test", "face_emotion": "t11_test", "voice_emotion": "t11_test"}, ["1"])},
            "masks": [], "pairs": [], "ranks": [], "scores": [], "first_order": []},
}


def prefix_of(prefix, task):
    return prefix.get(task, prefix["*"]) if isinstance(prefix, dict) else prefix


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


def passed(res, X, r, task):
    v = res.get((X, r, task))
    return bool(v and v["G"] >= 5 and v["G_ci"][0] > 0)


def within(res, X, r, task):
    v = res.get((X, r, task))
    return bool(v and (abs(v["G"]) <= 5 or v["G_ci"][0] <= 0 <= v["G_ci"][1]))


def verdicts(study, res):
    if study == "B":
        print(f"  calibration (C_attr hurts voice_emotion): {any(passed(res, 'C_attr', r, 'voice_emotion') for r in SIZES)}")
        print(f"  P1 (B_attr hurts face_emotion): {any(passed(res, 'B_attr', r, 'face_emotion') for r in SIZES)}")
        print(f"  original B 5% passes face_emotion: {passed(res, 'B', '5', 'face_emotion')}")
        last = {X: [r for r in SIZES if passed(res, X, r, "face_emotion")] for X in ["B_last_desc", "B_last_task"]}
        print(f"  position/context localizers passing face_emotion: {last}")
        for X, own, other in [("B_spec", "face_emotion", "voice_emotion"), ("C_spec", "voice_emotion", "face_emotion")]:
            ok = [r for r in SIZES if passed(res, X, r, own) and within(res, X, r, other)]
            print(f"  F1 {X}: hurts {own} while sparing {other} at sizes {ok}")
    elif study == "A13":  # T8 rule: meaningful own drop, every off-target task within limits
        own = passed(res, "A_spec", "1", "scene")
        bad = [t for t in STUDIES["A13"]["tasks"][1:] if not within(res, "A_spec", "1", t)]
        missing = [t for t in STUDIES["A13"]["tasks"] if res.get(("A_spec", "1", t)) is None]
        print(f"  A_spec 1%: meaningful scene drop {own}; off-target violations {bad}; not run {missing}")
        print(f"  selective lesion: {own and not bad and not missing}")
    else:
        print(f"  P1 (A_attr hurts scene): {[r for r in SIZES if passed(res, 'A_attr', r, 'scene')]}")
        print(f"  position (A_last_desc hurts scene): {[r for r in SIZES if passed(res, 'A_last_desc', r, 'scene')]}")
        ok = [r for r in SIZES if passed(res, "A_spec", r, "scene") and within(res, "A_spec", r, "object")]
        print(f"  F1 A_spec: hurts scene while sparing object at sizes {ok}")


def main(runs, split="val", study="B"):
    runs, S = Path(runs), STUDIES[study]
    masks = runs / "masks"
    print("== 1. masks")
    for X in S["masks"]:
        if not (masks / X / "masks.json").exists():
            print(f"  {X}: not built")
            continue
        info = json.loads((masks / X / "masks.json").read_text())
        for r in SIZES:
            f = info["fracs"][r]
            print(f"  {X} {r}%: split-half J {f['split_half_jaccard']:.3f} (random {f['random_jaccard']:.3f}) "
                  f"layers {f['per_layer']}")
        if "top5_share_by_position" in info:
            print(f"  {X}: mean m {info['mean_m']:.3f}; top-5% attribution by position {info['top5_share_by_position']}")

    print(f"\n== 2. G on {split}: target drop - mean random drop, points [unit CI] [unit+seed CI] seeds")
    rng = np.random.default_rng(0)
    res = {}
    for X, (prefix, sizes) in S[split].items():
        for r in sizes:
            for task in S["tasks"]:
                v = cell(runs, X, r, task, rng, prefix_of(prefix, task), split)
                res[X, r, task] = v
                if v is None:
                    print(f"  {X:12s} {r:>2s}% {task:14s} not run")
                    continue
                print(f"  {X:12s} {r:>2s}% {task:14s} n={v['n']:3d} G {v['G']:+5.1f} "
                      f"[{v['G_ci'][0]:+5.1f}, {v['G_ci'][1]:+5.1f}] "
                      f"[{v['G_ci_seed'][0]:+5.1f}, {v['G_ci_seed'][1]:+5.1f}] seeds "
                      + "/".join(f"{x:+.1f}" for x in v["G_per_seed"]))

    print(f"\n== 3. G_AUROC on {split} (tasks with option logits)")
    base = f"logit_{split}_baseline"
    for X, (prefix, sizes) in S[split].items():
        for r in sizes:
            for task in S["tasks"]:
                pre = prefix_of(prefix, task)
                target = runs / f"{pre}_{X}_target_{r}" / f"{task}.{split}.jsonl"
                if res.get((X, r, task)) is None or not (runs / base / f"{task}.{split}.jsonl").exists() \
                        or "option_logits" not in json.loads(open(target).readline()):  # T8 runs saved none
                    continue
                logit_report.main(runs, task, split, base, f"{pre}_{X}_target_{r}", f"{pre}_{X}_random_{r}_s*")

    print("\n== 4. attribution masks vs the original t-test masks (5%)")
    for A, T in S["pairs"]:
        if not all((masks / x / "target_5.npy").exists() for x in (A, T)):
            continue
        a, t = (np.load(masks / x / "target_5.npy") for x in (A, T))
        ra, rt = (np.load(masks / x / "random_5_s0.npy") for x in (A, T))
        print(f"  J({A}, {T}) = {jaccard(a, t):.3f}; layer-matched random pair {jaccard(ra, rt):.3f}")
    (k1, x1), (k2, x2) = S["scores"] or [(None, "-"), (None, "-")]
    if all((masks / x / "score.npy").exists() for x in (x1, x2)):
        f, v = (np.load(masks / x / "score.npy").ravel() for x in (x1, x2))
        print(f"  correlation of {k1} and {k2} attribution over all neurons: r = {np.corrcoef(f, v)[0, 1]:.3f}")
    for A, T in S["ranks"]:
        if (masks / A / "target_5.npy").exists():
            a, tval = np.load(masks / A / "target_5.npy"), np.load(masks / T / "t.npy")
            pct = (tval.ravel().argsort().argsort() / tval.size).reshape(tval.shape)
            print(f"  {A} 5% neurons sit at median percentile {np.median(pct[a]) * 100:.1f} of {T}'s t "
                  f"(top 5% = 95-100); {np.mean(pct[a] >= 0.95) * 100:.1f}% of them are in {T}'s top 5%")

    print("\n== 4b. first-order predicted drop of mean log p(correct): attribution summed over a mask's neurons")
    scores = {k: np.load(masks / x / "score.npy") for k, x in S["scores"] if (masks / x / "score.npy").exists()}
    if len(scores) == 2:
        print(f"  mask                 {k1} target / random   {k2} target / random")
        for X in S["first_order"]:
            if not (masks / X / "target_5.npy").exists():
                continue
            t5 = np.load(masks / X / "target_5.npy")
            rs = [np.load(masks / X / f"random_5_s{s}.npy") for s in range(3)]
            cols = [f"{scores[k][t5].sum():+7.3f} / {np.mean([scores[k][r].sum() for r in rs]):+7.3f}"
                    for k in (k1, k2)]
            print(f"  {X:12s} 5%        " + "       ".join(cols))

    print(f"\n== 5. pre-registered verdicts ({split})")
    if split == "val" or study == "A13":
        verdicts(study, res)
    if study == "A13":  # descriptive: voice_age scored by option scores, which never refuse (T10)
        from .t10_report import g
        G, per = g(runs, "t13_test_A_spec_target_1", [f"t13_test_A_spec_random_1_s{s}" for s in range(3)],
                   "voice_age", "test", "logit_pred")
        print(f"  voice_age by option scores: G {G:+.1f}, per seed " + "/".join(f"{x:+.1f}" for x in per))


if __name__ == "__main__":
    main(*sys.argv[1:])
