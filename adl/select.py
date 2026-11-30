"""Turn captured activations into neuron masks.

welch   Honarmand et al.: Welch t of target vs control items on the per-item mean gate activation,
        28 layers ranked together, top `frac` (largest positive t) kept. Also a split-half check:
        the same selection on two disjoint halves of the groups (actors for CREMA-D), and their Jaccard.
conact  Zhao et al. Sec. 3.1: firing probability per label, ConAct margin to the argmax label.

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
            "n_target_groups": len(set(xg)), "n_control_groups": len(set(yg)),
            "t_quantiles": {q: float(np.quantile(t, q)) for q in (0.5, 0.9, 0.99, 0.999)},
            "fracs": {}}
    for frac in FRACS:
        name = f"{frac * 100:g}"
        target = top_fraction(t, frac)
        np.save(out / f"target_{name}.npy", target)
        for s in range(a.seeds):
            np.save(out / f"random_{name}_s{s}.npy", layer_matched_random(target, s))
        info["fracs"][name] = {
            "n": int(target.sum()), "per_layer": target.sum(1).tolist(), "min_t": float(t[target].min()),
            "split_half_jaccard": jaccard(top_fraction(t1, frac), top_fraction(t2, frac)),
            "random_jaccard": jaccard(layer_matched_random(target, 100), layer_matched_random(target, 101))}
    (out / "masks.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "fracs"}, indent=1))
    for name, f in info["fracs"].items():
        print(f"{name}%: n={f['n']} min_t={f['min_t']:.2f} split-half J={f['split_half_jaccard']:.3f} "
              f"(random {f['random_jaccard']:.3f}) layers={f['per_layer']}")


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
    a = ap.parse_args()
    welch_main(a) if a.cmd == "welch" else conact_main(a)


if __name__ == "__main__":
    main()
