"""T11 (B), T12 (A), T13 (A_spec, every T8 task), T14 (B at the video tokens) and T15 (A at the image tokens)
numbers in one place (docs/test-plan.md).
    python -m adl.t11_report results/runs [val|test] [B|A|A13|B14|A15|SW]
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
from .test_report import TASKS as T8_TASKS
from .test_report import cell

SIZES = ["1", "5"]
SWEEP_SIZES = ["0.1", "0.25", "0.5", "1", "2", "5", "10", "20"]  # T27d
RAV_TASKS = ["rav_face_emotion", "rav_voice_emotion", "rav_face_sex", "rav_voice_sex", "rav_voice_sentence"]
RAV_DESC = ["rav_face_intensity", "rav_voice_intensity"]  # T20c: descriptive, outside the verdicts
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
    # T14: a family label is <mask dir>@<where>: zeroed only on the media tokens, only after them, or
    # everywhere (adl.lesion). The run prefix carries the where; B_attr@all is T11's run.
    "B14": {"tasks": ["face_emotion", "voice_emotion", "scene"],
            "test_tasks": T8_TASKS,
            "val": {"B_media@media": ("t14_val_media", ["0.1", "0.25", "0.5"] + SIZES),
                    "C_media@media": ("t14_val_media", SIZES),
                    "B_attr@media": ("t14_val_media", ["1"]), "B_attr@post": ("t14_val_post", ["1"]),
                    "B_attr@all": ("t11_val", ["1"]), "B_media@all": ("t14_val_all", SIZES)},
            "test": {"B_media@media": ("t14_test_media", SIZES), "B_media@all": ("t14_test_all", SIZES)},
            "masks": ["B_media", "C_media"],
            "pairs": [("B_media", "C_media"), ("B_media", "B_attr"), ("C_media", "C_attr"), ("B_media", "B"),
                      ("C_media", "C")],
            "ranks": [("B_media", "B"), ("C_media", "C")], "scores": [("face", "B_media"), ("voice", "C_media")],
            "first_order": ["B_media", "C_media", "B_attr", "C_attr"]},
    # T16: B at the video tokens without the neurons that matter most for voice (excl), or face minus voice (spec).
    "B16": {"tasks": ["face_emotion", "voice_emotion", "scene"],
            "test_tasks": T8_TASKS,
            "val": {"B_media_excl@media": ("t16_val_media", SIZES), "B_media_spec@media": ("t16_val_media", SIZES),
                    "B_media@media": ("t14_val_media", SIZES)},
            "test": {"B_media_excl@media": ("t14_test_media", SIZES), "B_media_spec@media": ("t14_test_media", SIZES)},
            "masks": ["B_media_excl", "B_media_spec"],
            "pairs": [("B_media_excl", "B_media"), ("B_media_spec", "B_media"), ("B_media_excl", "C_media"),
                      ("B_media_spec", "C_media")],
            "ranks": [], "scores": [("face", "B_media"), ("voice", "C_media")],
            "first_order": ["B_media", "B_media_excl", "B_media_spec", "C_media"]},
    # T17: the T16 recipe for C; C_media keeps T14's run prefix.
    "C17": {"tasks": ["voice_emotion", "face_emotion", "scene", "voice_sex", "voice_sentence", "voice_age"],
            "test_tasks": T8_TASKS,
            "val": {"C_media_excl@media": ("t17_val_media", SIZES), "C_media@media": ("t14_val_media", SIZES)},
            "test": {"C_media_excl@media": ("t14_test_media", SIZES), "C_media@media": ("t14_test_media", SIZES)},
            "masks": ["C_media_excl", "C_media"],
            "pairs": [("C_media_excl", "C_media"), ("C_media_excl", "B_media")],
            "ranks": [], "scores": [("voice", "C_media"), ("face", "B_media")],
            "first_order": ["C_media", "C_media_excl", "B_media", "B_media_excl"]},
    # T18: C also excluding the neurons that matter most for voice_sex, voice_age and answering at all.
    "C18": {"tasks": ["voice_emotion", "face_emotion", "scene", "voice_sex", "voice_sentence", "voice_age"],
            "test_tasks": T8_TASKS,
            "val": {"C_media_excl2@media": ("t18_val_media", SIZES), "C_media_excl@media": ("t17_val_media", SIZES)},
            "test": {"C_media_excl2@media": ("t14_test_media", SIZES)},
            "masks": ["C_media_excl2", "C_media_excl"],
            "pairs": [("C_media_excl2", "C_media_excl"), ("C_media_excl2", "C_media"), ("C_media_excl2", "B_media")],
            "ranks": [], "scores": [("voice", "C_media"), ("face", "B_media")],
            "first_order": ["C_media", "C_media_excl", "C_media_excl2", "B_media_excl"]},
    # T19: C_media_excl2 1% again, on test items no T18 run used, against the intact model on the same items.
    "C19": {"tasks": T8_TASKS, "test_tasks": T8_TASKS, "base": "t19_test_fresh_baseline",
            "test": {"C_media_excl2@media": ("t19_test_fresh", ["1"])},
            "masks": ["C_media_excl2"], "pairs": [], "ranks": [], "scores": [], "first_order": []},
    # T20a: B and C zeroed together on the T8 test items, next to each alone.
    "BC20": {"tasks": T8_TASKS, "test_tasks": T8_TASKS,
             "test": {"BC_media@media": ("t14_test_media", ["u"]), "B_media_excl@media": ("t14_test_media", ["5"]),
                      "C_media_excl2@media": ("t14_test_media", ["1"])},
             "masks": [], "pairs": [], "ranks": [], "scores": [], "first_order": []},
    # T20b: the same three masks on RAVDESS, 24 actors no earlier step used.
    "R20": {"tasks": RAV_TASKS + RAV_DESC, "test_tasks": RAV_TASKS + RAV_DESC, "base": "t20_rav_baseline",
            "test": {"B_media_excl@media": ("t20_rav_media", ["5"]), "C_media_excl2@media": ("t20_rav_media", ["1"]),
                     "BC_media@media": ("t20_rav_media", ["u"])},
            "masks": [], "pairs": [], "ranks": [], "scores": [], "first_order": []},
    # T20b again with B at 1%, the size the paper reports (added after T27d; R20 stays as recorded).
    "R20B1": {"tasks": RAV_TASKS + RAV_DESC, "test_tasks": RAV_TASKS + RAV_DESC, "base": "t20_rav_baseline",
              "test": {"B_media_excl@media": ("t20_rav_media", ["1"])},
              "masks": [], "pairs": [], "ranks": [], "scores": [], "first_order": []},
    # T27d: the three passing families over every mask size, on the T8 test items (docs/size-sweep.md).
    "SW": {"tasks": T8_TASKS, "test_tasks": T8_TASKS,
           "test": {f"{X}@media": ("t14_test_media", SWEEP_SIZES)
                    for X in ("A_media_spec", "B_media_excl", "C_media_excl2")},
           "masks": [], "pairs": [], "ranks": [], "scores": [], "first_order": []},
    # T15: A at the image tokens, zeroed only on the media tokens.
    "A15": {"tasks": ["scene", "object", "voice_emotion", "voice_sentence", "voice_sex"],
            "test_tasks": T8_TASKS,
            "val": {"A_media@media": ("t15_val_media", SIZES), "A_media_spec@media": ("t15_val_media", SIZES)},
            "test": {"A_media@media": ("t14_test_media", SIZES), "A_media_spec@media": ("t14_test_media", SIZES)},
            "masks": ["A_media", "A_media_spec"],
            "pairs": [("A_media", "A_media_spec"), ("A_media", "A_spec"), ("A_media", "B_media")],
            "ranks": [], "scores": [("scene", "A_media"), ("face", "B_media")],
            "first_order": ["A_media", "A_media_spec", "A_spec", "B_media"]},
    # T27a: the three T8-passing masks zeroed at every position, next to the same items zeroed on the media only.
    "T27a": {"tasks": T8_TASKS, "test_tasks": T8_TASKS,
            "test": {f"{m}@{w}": (p, [r]) for m, r in [("A_media_spec", "5"), ("B_media_excl", "5"), ("C_media_excl2", "1")]
                     for w, p in [("media", "t14_test_media"), ("all", "t27_test_all")]},
            "masks": [], "pairs": [], "ranks": [], "scores": [], "first_order": []},
}
T27_OWN = {"A_media_spec": "scene", "B_media_excl": "face_emotion", "C_media_excl2": "voice_emotion"}
# T28: B with its exclusion checked in pre, media and post separately, zeroed at all positions. Val against
# `baseline`, test on T19's fresh items against the intact model there.
STUDIES["T28"] = {"tasks": T8_TASKS, "test_tasks": T8_TASKS,
                  "base": {"test": "t19_test_fresh_baseline"},
                  "val": {"B_all_excl@all": ("t28_val_all", ["2", "5"])},
                  "test": {"B_all_excl@all": ("t28_test_fresh_all", ["2", "5"])},
                  "masks": ["B_all_excl", "B_media_excl_check"], "pairs": [("B_all_excl", "B_media_excl")],
                  "ranks": [], "scores": [], "first_order": []}


def base_of(S, split, default):
    """A study's baseline run tag; "base" may name one per split."""
    b = S.get("base", default)
    return b.get(split, default) if isinstance(b, dict) else b


def mask_of(X):
    """The mask directory of a family label such as B_media@media."""
    return X.split("@")[0]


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


def lesion_verdict(res, X, r, own, tasks):
    """T20: every own task drops meaningfully, every other task within limits."""
    ok = all(passed(res, X, r, t) for t in own)
    bad = [t for t in tasks if t not in own and not within(res, X, r, t)]
    print(f"  {X} {r}: own drop ({', '.join(own)}) {ok}; off-target violations {bad}")
    print(f"  {X} {r}: selective lesion {ok and not bad}")


def t8_verdict(res, X, r, own_task, tasks):
    """T8 rule: meaningful own drop, every off-target task within limits."""
    own = passed(res, X, r, own_task)
    bad = [t for t in tasks if t != own_task and not within(res, X, r, t)]
    missing = [t for t in tasks if res.get((X, r, t)) is None]
    print(f"  {X} {r}%: meaningful {own_task} drop {own}; off-target violations {bad}; not run {missing}")
    print(f"  {X} {r}%: selective lesion {own and not bad and not missing}")


def verdicts(study, res, split="val"):
    if study == "B":
        print(f"  calibration (C_attr hurts voice_emotion): {any(passed(res, 'C_attr', r, 'voice_emotion') for r in SIZES)}")
        print(f"  P1 (B_attr hurts face_emotion): {any(passed(res, 'B_attr', r, 'face_emotion') for r in SIZES)}")
        print(f"  original B 5% passes face_emotion: {passed(res, 'B', '5', 'face_emotion')}")
        last = {X: [r for r in SIZES if passed(res, X, r, "face_emotion")] for X in ["B_last_desc", "B_last_task"]}
        print(f"  position/context localizers passing face_emotion: {last}")
        for X, own, other in [("B_spec", "face_emotion", "voice_emotion"), ("C_spec", "voice_emotion", "face_emotion")]:
            ok = [r for r in SIZES if passed(res, X, r, own) and within(res, X, r, other)]
            print(f"  F1 {X}: hurts {own} while sparing {other} at sizes {ok}")
    elif study == "A13":
        t8_verdict(res, "A_spec", "1", "scene", STUDIES["A13"]["tasks"])
    elif study in ("BC20", "R20", "R20B1"):  # T20: own tasks per family; B+C must hurt both emotion tasks
        tasks = RAV_TASKS if study.startswith("R20") else T8_TASKS
        face, voice = [t for t in tasks if t.endswith("face_emotion")], [t for t in tasks if t.endswith("voice_emotion")]
        own = {"B_media_excl@media": face, "C_media_excl2@media": voice, "BC_media@media": face + voice}
        for X, (_, sizes) in STUDIES[study]["test"].items():
            if any(res.get((X, sizes[0], t)) for t in tasks):
                lesion_verdict(res, X, sizes[0], own[X], tasks)
    elif study == "T27a":
        for X, (_, (r,)) in STUDIES["T27a"]["test"].items():
            if any(res.get((X, r, t)) for t in T8_TASKS):
                t8_verdict(res, X, r, T27_OWN[mask_of(X)], T8_TASKS)
        print("  descriptive: dG = G(all) - G(media), same items, points")
        for M, own in T27_OWN.items():
            r = STUDIES["T27a"]["test"][f"{M}@all"][1][0]
            cells = [(t, res.get((f"{M}@media", r, t)), res.get((f"{M}@all", r, t))) for t in T8_TASKS]
            if any(a for _, _, a in cells):
                print(f"  {M} {r}%: " + "  ".join(f"{t} {a['G'] - m['G']:+.1f}" for t, m, a in cells if m and a))
    elif study == "T28":
        for X, (_, sizes) in STUDIES["T28"][split].items():
            for r in sizes:
                if any(res.get((X, r, t)) for t in T8_TASKS):
                    t8_verdict(res, X, r, "face_emotion", T8_TASKS)
    elif study == "SW":  # T27d: the T8 rule at every size that has all tasks run
        own = {"A_media_spec@media": "scene", "B_media_excl@media": "face_emotion",
               "C_media_excl2@media": "voice_emotion"}
        for X, (_, sizes) in STUDIES[study]["test"].items():
            for r in sizes:
                if any(res.get((X, r, t)) for t in T8_TASKS):
                    t8_verdict(res, X, r, own[X], T8_TASKS)
    elif study in ("B14", "A15", "B16", "C17", "C18", "C19") and split == "test":
        own_task = {"A15": "scene", "C17": "voice_emotion", "C18": "voice_emotion",
                    "C19": "voice_emotion"}.get(study, "face_emotion")
        for X, (_, sizes) in STUDIES[study]["test"].items():
            for r in sizes:
                if any(res.get((X, r, t)) for t in T8_TASKS):
                    t8_verdict(res, X, r, own_task, T8_TASKS)
    elif study == "A15":
        for X in STUDIES["A15"]["val"]:
            exist = [r for r in SIZES if passed(res, X, r, "scene")]
            only = [r for r in exist if all(within(res, X, r, t) for t in STUDIES["A15"]["tasks"][1:])]
            print(f"  {X}: existence (hurts scene) at sizes {exist}; scene-only on val at sizes {only}")
    elif study == "B16":
        for X in ["B_media_excl@media", "B_media_spec@media"]:
            exist = [r for r in SIZES if passed(res, X, r, "face_emotion")]
            only = [r for r in exist if within(res, X, r, "voice_emotion")]
            print(f"  {X}: existence (hurts face_emotion) at sizes {exist}; face-only on val at sizes {only}")
    elif study in ("C17", "C18"):
        for X in STUDIES[study]["val"]:
            exist = [r for r in SIZES if passed(res, X, r, "voice_emotion")]
            only = [r for r in exist if all(within(res, X, r, t) for t in STUDIES[study]["tasks"][1:])]
            print(f"  {X}: existence (hurts voice_emotion) at sizes {exist}; voice-only on val at sizes {only}")
    elif study == "B14":
        cal = [r for r in SIZES if passed(res, "C_media@media", r, "voice_emotion")]
        exist = [r for r in STUDIES["B14"]["val"]["B_media@media"][1] if passed(res, "B_media@media", r, "face_emotion")]
        face_only = [r for r in exist if within(res, "B_media@media", r, "voice_emotion")]
        neuron = [r for r in face_only if passed(res, "B_media@all", r, "face_emotion")
                  and within(res, "B_media@all", r, "voice_emotion")]
        print(f"  calibration (C_media@media hurts voice_emotion) at sizes {cal}")
        print(f"  existence (B_media@media hurts face_emotion) at sizes {exist}")
        print(f"  face-only (and spares voice_emotion) at sizes {face_only}")
        print(f"  neuron level (B_media@all hurts face, spares voice) at sizes {neuron}")
        for X in ["B_attr@all", "B_attr@post", "B_attr@media"]:
            v = res.get((X, "1", "face_emotion"))
            print(f"  E3 (descriptive) {X} 1% face_emotion G: " + ("not run" if v is None else f"{v['G']:+.1f}"))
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

    tasks = S.get(f"{split}_tasks", S["tasks"])
    print(f"\n== 2. G on {split}: target drop - mean random drop, points [unit CI] [unit+seed CI] seeds")
    rng = np.random.default_rng(0)
    res = {}
    for X, (prefix, sizes) in S[split].items():
        for r in sizes:
            for task in tasks:
                v = cell(runs, mask_of(X), r, task, rng, prefix_of(prefix, task), split, base_of(S, split, "baseline"))
                res[X, r, task] = v
                if v is None:
                    print(f"  {X:14s} {r:>2s}% {task:14s} not run")
                    continue
                print(f"  {X:14s} {r:>2s}% {task:14s} n={v['n']:3d} G {v['G']:+5.1f} "
                      f"[{v['G_ci'][0]:+5.1f}, {v['G_ci'][1]:+5.1f}] "
                      f"[{v['G_ci_seed'][0]:+5.1f}, {v['G_ci_seed'][1]:+5.1f}] seeds "
                      + "/".join(f"{x:+.1f}" for x in v["G_per_seed"]))

    print(f"\n== 3. G_AUROC on {split} (tasks with option logits)")
    base = base_of(S, split, f"logit_{split}_baseline")
    for X, (prefix, sizes) in S[split].items():
        for r in sizes:
            for task in tasks:
                pre, M = prefix_of(prefix, task), mask_of(X)
                target = runs / f"{pre}_{M}_target_{r}" / f"{task}.{split}.jsonl"
                if res.get((X, r, task)) is None or not (runs / base / f"{task}.{split}.jsonl").exists() \
                        or "option_logits" not in json.loads(open(target).readline()):  # T8 runs saved none
                    continue
                print(f"  -- {X} {r}% {task}")
                logit_report.main(runs, task, split, base, f"{pre}_{M}_target_{r}", f"{pre}_{M}_random_{r}_s*")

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
    if split == "val" or study in ("A13", "B14", "A15", "B16", "C17", "C18", "C19", "BC20", "R20", "R20B1", "T27a", "T28", "SW"):
        verdicts(study, res, split)
    if study in ("R20", "R20B1"):  # T20b pre-check: the intact model must beat chance on both emotion tasks
        for t in RAV_TASKS + RAV_DESC:
            p = runs / S["base"] / f"{t}.test.summary.json"
            if p.exists():
                s = json.loads(p.read_text())
                print(f"  baseline {t}: acc {s['accuracy']:.3f} chance {s['chance']:.3f} p {s['p_above_chance']:.2g}")
    if study == "A13":  # descriptive: voice_age scored by option scores, which never refuse (T10)
        from .t10_report import g
        G, per = g(runs, "t13_test_A_spec_target_1", [f"t13_test_A_spec_random_1_s{s}" for s in range(3)],
                   "voice_age", "test", "logit_pred")
        print(f"  voice_age by option scores: G {G:+.1f}, per seed " + "/".join(f"{x:+.1f}" for x in per))


if __name__ == "__main__":
    main(*sys.argv[1:])
