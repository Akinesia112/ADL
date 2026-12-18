"""Turn captured activations into neuron masks.

welch   Honarmand et al.: Welch t of target vs control items on the per-item mean gate activation,
        28 layers ranked together, top `frac` (largest positive t) kept. Also a split-half check:
        the same selection on two disjoint halves of the groups (actors for CREMA-D), and their Jaccard.
conact  Zhao et al. Sec. 3.1: firing probability per label, ConAct margin to the argmax label.
attr    T11: mean attribution score from adl.attribute, top `frac` (largest predicted drop) kept.
        --group media (T14) scores by the attribution on the media tokens only.
        --exclude (T16) skips the neurons with the largest |attribution| on another task.
means   Writes mean.npy for an attribution dir: `attr` reads it where the per-item attr.npy is absent.
union   T20: several target masks zeroed together, as target_u with layer-matched random_u_s*.

Every target mask gets layer-matched random masks (same neuron count in each layer).
    python -m adl.select welch --target ACTS[:emotion!=NEU] --control ACTS[:emotion=NEU] --out DIR
    python -m adl.select conact --acts ACTS --out DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .omni import N_GATE, N_LAYERS

FRACS = (0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1)


def top_fraction(score, frac):
    k = round(score.size * frac)
    mask = np.zeros(score.size, dtype=bool)
    mask[np.argpartition(score.ravel(), -k)[-k:]] = True
    return mask.reshape(score.shape)


def layer_matched_random(mask, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros_like(mask)
    for layer, count in enumerate(mask.sum(1)):
        out[layer, rng.choice(N_GATE, int(count), replace=False)] = True
    return out


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


# ---------- Welch t ----------

def parse_spec(spec):
    """'runs/x/acts/task.loc:emotion!=NEU' -> (path, key, op, value); no ':' means every item."""
    path, _, cond = spec.partition(":")
    if not cond:
        return Path(path), None, None, None
    op = "!=" if "!=" in cond else "="
    key, value = cond.split(op)
    return Path(path), key, op, value


def load_group(spec, stat):
    path, key, op, value = parse_spec(spec)
    meta = json.loads((path / "meta.json").read_text())
    assert np.load(path / "done.npy").all(), f"capture unfinished: {path}"
    keep = [i for i, l in enumerate(meta["labels"])
            if key is None or (l[key] == value) == (op == "=")]
    x = np.load(path / f"{stat}.npy", mmap_mode="r")
    groups = np.array([meta["actors"][i] or meta["ids"][i] for i in keep])
    return x, np.array(keep), groups


def welch_t(x, xi, y, yi):
    """Welch t per neuron, computed layer by layer to bound memory."""
    t = np.zeros((N_LAYERS, N_GATE), dtype=np.float32)
    for layer in range(N_LAYERS):
        a = x[xi, layer].astype(np.float32)
        b = y[yi, layer].astype(np.float32)
        se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        t[layer] = np.nan_to_num((a.mean(0) - b.mean(0)) / se, nan=0.0, posinf=0.0, neginf=0.0)
    return t


def half_of(*group_lists, seed=0):
    """Random half of all groups (actors, or image ids), so the two halves share no actor."""
    uniq = sorted(set().union(*map(set, group_lists)))
    np.random.default_rng(seed).shuffle(uniq)
    return set(uniq[: len(uniq) // 2])


def save_masks(out, score, half1, half2, info, seeds):
    """Top-fraction target masks of `score`, layer-matched random masks, split-half Jaccard, masks.json.
    `min_t` is the smallest selected score (a t value for welch, an attribution for attr)."""
    info["t_quantiles"] = {q: float(np.quantile(score, q)) for q in (0.5, 0.9, 0.99, 0.999)}
    info["fracs"] = {}
    for frac in FRACS:
        name = f"{frac * 100:g}"
        target = top_fraction(score, frac)
        np.save(out / f"target_{name}.npy", target)
        for s in range(seeds):
            np.save(out / f"random_{name}_s{s}.npy", layer_matched_random(target, s))
        info["fracs"][name] = {
            "n": int(target.sum()), "per_layer": target.sum(1).tolist(), "min_t": float(score[target].min()),
            "split_half_jaccard": jaccard(top_fraction(half1, frac), top_fraction(half2, frac)),
            "random_jaccard": jaccard(layer_matched_random(target, 100), layer_matched_random(target, 101))}
    (out / "masks.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "fracs"}, indent=1))
    for name, f in info["fracs"].items():
        print(f"{name}%: n={f['n']} min={f['min_t']:.3g} split-half J={f['split_half_jaccard']:.3f} "
              f"(random {f['random_jaccard']:.3f}) layers={f['per_layer']}")


def welch_main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, xi, xg = load_group(a.target, a.stat)
    y, yi, yg = load_group(a.control, a.stat)
    t = welch_t(x, xi, y, yi)
    np.save(out / "t.npy", t)
    half = half_of(xg, yg)
    hx, hy = np.isin(xg, list(half)), np.isin(yg, list(half))
    t1 = welch_t(x, xi[hx], y, yi[hy])
    t2 = welch_t(x, xi[~hx], y, yi[~hy])
    info = {"target": a.target, "control": a.control, "stat": a.stat,
            "n_target": len(xi), "n_control": len(yi),
            "n_target_groups": len(set(xg)), "n_control_groups": len(set(yg))}
    save_masks(out, t, t1, t2, info, a.seeds)


# ---------- attribution (T11) ----------

def mean_attr(x, items):
    """Per-position-group mean over `items`, (3, 28, 18944). Layer by layer to bound memory."""
    per_group = np.zeros(x.shape[1:], dtype=np.float32)
    for layer in range(N_LAYERS):
        per_group[:, layer] = x[items, :, layer].mean(0)
    return per_group


def attr_meta(path):
    """meta.json of a finished attribution dir, and each item's group (its actor, or its id)."""
    meta = json.loads((path / "meta.json").read_text())
    assert np.load(path / "done.npy").all(), f"attribution unfinished: {path}"
    return meta, np.array([g or i for g, i in zip(meta["actors"], meta["ids"])])


def item_means(path, groups):
    """Mean attribution per position group over all items and over each actor half, (3, 3, 28, 18944).
    The per-item attr.npy is about 2 GB a task and stays on the server; a clone has mean.npy from `means`."""
    if not (path / "attr.npy").exists():
        return np.load(path / "mean.npy")
    x = np.load(path / "attr.npy", mmap_mode="r")
    in_half = np.isin(groups, list(half_of(groups)))
    return np.stack([mean_attr(x, np.flatnonzero(h)) for h in (np.ones_like(in_half), in_half, ~in_half)])


def attr_scores(path, group=None):
    """Mean attribution over all items and over each actor half, plus the per-position means.
    The score is the sum over position groups, or one group's (pre, media, post) if `group` is set."""
    meta, groups = attr_meta(path)
    pick = (lambda pg: pg.sum(0)) if group is None else (lambda pg: pg[meta["groups"].index(group)])
    per_group, half1, half2 = item_means(path, groups)
    return pick(per_group), [pick(half1), pick(half2)], per_group, meta, groups


def means_main(a):
    path = Path(a.attr)
    assert (path / "attr.npy").exists(), f"no per-item attribution in {path}"
    np.save(path / "mean.npy", item_means(path, attr_meta(path)[1]))


def attr_main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(a.attr)
    score, (s1, s2), per_group, meta, groups = attr_scores(path, a.group)
    info = {"attr": str(path), "group": a.group, "n_items": len(groups), "n_groups": len(set(groups)),
            "mean_m": float(np.load(path / "m.npy").mean())}
    if a.minus:  # T11 F1: z(this task) - z(other task), each scaled by its own std over all neurons
        other, (o1, o2), _, _, _ = attr_scores(Path(a.minus), a.group)
        z = lambda s: s / s.std()
        score, s1, s2 = z(score) - z(other), z(s1) - z(o1), z(s2) - z(o2)
        info["minus"] = a.minus
    if a.exclude:  # T16: never pick a neuron whose |attribution| on another task is in that task's top fraction
        drop = np.any([top_fraction(np.abs(attr_scores(Path(e), a.group)[0]), a.exclude_top)
                       for e in a.exclude], axis=0)
        score, s1, s2 = (np.where(drop, -np.inf, x) for x in (score, s1, s2))
        info["exclude"], info["exclude_top"] = a.exclude, a.exclude_top
    top = top_fraction(score, 0.05)
    share = per_group[:, top].sum(1) / per_group[:, top].sum()  # this task's attribution, by position
    info["top5_share_by_position"] = dict(zip(meta["groups"], share.round(4).tolist()))
    np.save(out / "score.npy", score)
    save_masks(out, score, s1, s2, info, a.seeds)


# ---------- ConAct ----------

def firing_prob(acts, label):
    meta = json.loads((acts / "meta.json").read_text())
    pos = np.load(acts / "pos.npy", mmap_mode="r")
    n_valid = np.load(acts / "n_valid.npy")
    assert np.load(acts / "done.npy").all(), f"capture unfinished: {acts}"
    labels = np.array([l[label] for l in meta["labels"]])
    values = sorted(set(labels))
    # Same item count per label (Zhao caps the pool the same way): a smaller pool has noisier P,
    # which would otherwise win more ConAct margins.
    cap = min(int((labels == v).sum()) for v in values)
    picks = {v: np.flatnonzero(labels == v)[:cap] for v in values}
    P = np.stack([pos[picks[v]].sum(0, dtype=np.int64) / n_valid[picks[v]].sum() for v in values])
    return values, P, {v: {"available": int((labels == v).sum()), "used": cap} for v in values}


def conact_main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    values, P, counts = firing_prob(Path(a.acts), a.label)
    srt = np.sort(P, axis=0)
    margin, winner = srt[-1] - srt[-2], P.argmax(0)
    info = {"items_per_label": counts, "frac": a.frac, "masks": {}}
    for k, v in enumerate(values):
        target = top_fraction(np.where(winner == k, margin, 0.0), a.frac)
        masks = {f"conact_{v}": target}
        masks.update({f"random_{v}_s{s}": layer_matched_random(target, s) for s in range(a.seeds)})
        for name, m in masks.items():
            np.save(out / f"{name}.npy", m)
            info["masks"][name] = {"n": int(m.sum()), "per_layer": m.sum(1).tolist()}
    (out / "masks.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def union_main(a):
    """T20: zero several target masks together; fresh layer-matched random masks of the union's size."""
    target = np.any([np.load(p) for p in a.masks], axis=0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "target_u.npy", target)
    for s in range(a.seeds):
        np.save(out / f"random_u_s{s}.npy", layer_matched_random(target, s))
    info = {"sources": a.masks, "n": int(target.sum()), "per_layer": target.sum(1).tolist()}
    (out / "masks.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("welch")
    w.add_argument("--target", required=True)
    w.add_argument("--control", required=True)
    w.add_argument("--stat", default="mean", choices=["mean", "last", "modal"])
    w.add_argument("--seeds", type=int, default=3)
    w.add_argument("--out", required=True)
    c = sub.add_parser("conact")
    c.add_argument("--acts", required=True)
    c.add_argument("--label", default="emotion")
    c.add_argument("--frac", type=float, default=0.005)
    c.add_argument("--seeds", type=int, default=1)
    c.add_argument("--out", required=True)
    t = sub.add_parser("attr")
    t.add_argument("--attr", required=True, help="runs/<tag>/attr/<task>.<split> from adl.attribute")
    t.add_argument("--minus", help="another attribution dir; score = z(attr) - z(minus) (T11 F1)")
    t.add_argument("--group", choices=["pre", "media", "post"], help="score one position group only (T14)")
    t.add_argument("--exclude", nargs="+", help="other attribution dirs; their neurons with the largest |attribution| are never picked")
    t.add_argument("--exclude-top", type=float, default=0.1, help="the fraction --exclude drops (T16)")
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--out", required=True)
    m = sub.add_parser("means")
    m.add_argument("--attr", required=True, help="attribution dir; writes mean.npy next to attr.npy")
    u = sub.add_parser("union")
    u.add_argument("--masks", nargs="+", required=True, help="target .npy masks to zero together")
    u.add_argument("--seeds", type=int, default=3)
    u.add_argument("--out", required=True)
    a = ap.parse_args()
    {"welch": welch_main, "conact": conact_main, "attr": attr_main, "means": means_main, "union": union_main}[a.cmd](a)


if __name__ == "__main__":
    main()
