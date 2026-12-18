"""Check whether a localizer t-map tracks prompt length instead of the intended contrast.

The "mean" statistic averages over every valid prompt token, text included, so a longer clip
or a larger image raises the media share of that average. For each contrast this prints the
token counts per group, then compares the original t-map with three length-robust variants:
    modal   Welch t on the mean over media tokens only
    resid   Welch t on "mean" after regressing out the token count (pooled over both groups)
    length  correlation of "mean" with the token count inside the control group only
and writes the modal and resid masks (plus layer-matched random masks) next to the originals:
    python -m adl.confound --runs $ADL_ROOT/runs
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .omni import N_GATE, N_LAYERS
from .root import data_root
from .select import FRACS, jaccard, layer_matched_random, load_group, top_fraction, welch_t

CONTRASTS = {
    "A": ("describe_scene.loc", "describe_object.loc"),
    "B": ("describe_face.loc:emotion!=NEU", "describe_face.loc:emotion=NEU"),
    "C": ("describe_voice.loc:emotion!=NEU", "describe_voice.loc:emotion=NEU"),
}


def n_tokens(spec_path, idx):
    return np.load(spec_path / "n_valid.npy")[idx].astype(np.float64)


def resid_t(x, xi, y, yi, nx, ny):
    """Welch t after removing a pooled linear effect of token count, layer by layer."""
    z = np.concatenate([nx, ny])
    z = z - z.mean()
    t = np.zeros((N_LAYERS, N_GATE), dtype=np.float32)
    for layer in range(N_LAYERS):
        a = x[xi, layer].astype(np.float32)
        b = y[yi, layer].astype(np.float32)
        v = np.concatenate([a, b])
        beta = (z[:, None] * (v - v.mean(0))).sum(0) / (z ** 2).sum()
        r = v - beta[None, :] * z[:, None].astype(np.float32)
        ra, rb = r[: len(a)], r[len(a):]
        se = np.sqrt(ra.var(0, ddof=1) / len(ra) + rb.var(0, ddof=1) / len(rb))
        t[layer] = np.nan_to_num((ra.mean(0) - rb.mean(0)) / se, nan=0.0, posinf=0.0, neginf=0.0)
    return t


def length_corr(y, yi, ny):
    """Per-neuron Pearson r between activation and token count inside one group."""
    z = (ny - ny.mean()) / ny.std()
    r = np.zeros((N_LAYERS, N_GATE), dtype=np.float32)
    for layer in range(N_LAYERS):
        b = y[yi, layer].astype(np.float32)
        b = (b - b.mean(0)) / (b.std(0) + 1e-6)
        r[layer] = (z[:, None].astype(np.float32) * b).mean(0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="default: $ADL_ROOT/runs")
    ap.add_argument("--only", nargs="*", default=list(CONTRASTS))
    a = ap.parse_args()
    runs = Path(a.runs) if a.runs else data_root() / "runs"
    acts = runs / "loc/acts"
    report = {}
    for name in a.only:
        tgt, ctl = (str(acts / s) for s in CONTRASTS[name])
        x, xi, _ = load_group(tgt, "mean")
        y, yi, _ = load_group(ctl, "mean")
        nx = n_tokens(Path(tgt.split(":")[0]), xi)
        ny = n_tokens(Path(ctl.split(":")[0]), yi)
        t_saved = np.load(runs / "masks" / name / "t.npy")
        t_mean = welch_t(x, xi, y, yi)
        xm, _, _ = load_group(tgt, "modal")
        ym, _, _ = load_group(ctl, "modal")
        t_modal = welch_t(xm, xi, ym, yi)
        t_res = resid_t(x, xi, y, yi, nx, ny)
        r_len = length_corr(y, yi, ny)
        pooled = np.sqrt((nx.var(ddof=1) + ny.var(ddof=1)) / 2)
        rep = {
            "tokens_target": [float(nx.mean()), float(nx.std()), float(nx.min()), float(nx.max())],
            "tokens_control": [float(ny.mean()), float(ny.std()), float(ny.min()), float(ny.max())],
            "tokens_cohen_d": float((nx.mean() - ny.mean()) / pooled) if pooled > 0 else None,
            "t_recomputed_equals_saved": bool(np.allclose(t_mean, t_saved, atol=1e-3)),
            "corr_t_with_length_r": float(np.corrcoef(t_mean.ravel(), r_len.ravel())[0, 1]),
            "corr_t_with_t_modal": float(np.corrcoef(t_mean.ravel(), t_modal.ravel())[0, 1]),
            "corr_t_with_t_resid": float(np.corrcoef(t_mean.ravel(), t_res.ravel())[0, 1]),
            "t_quantiles": {k: [float(np.quantile(v, q)) for q in (0.5, 0.99)]
                            for k, v in (("mean", t_mean), ("modal", t_modal), ("resid", t_res))},
            "jaccard_vs_original": {},
        }
        for frac in FRACS:
            f = f"{frac * 100:g}"
            orig = top_fraction(t_mean, frac)
            rep["jaccard_vs_original"][f] = {
                "modal": jaccard(orig, top_fraction(t_modal, frac)),
                "resid": jaccard(orig, top_fraction(t_res, frac)),
                "length_top": jaccard(orig, top_fraction(r_len, frac)),
                "random": jaccard(orig, layer_matched_random(orig, 100)),
            }
        for variant, t in (("modal", t_modal), ("resid", t_res)):
            out = runs / "masks" / f"{name}_{variant}"
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "t.npy", t)
            for frac in FRACS:
                f = f"{frac * 100:g}"
                m = top_fraction(t, frac)
                np.save(out / f"target_{f}.npy", m)
                for s in range(3):
                    np.save(out / f"random_{f}_s{s}.npy", layer_matched_random(m, s))
            (out / "masks.json").write_text(json.dumps(
                {"variant": variant, "from": name, "per_layer": {f"{fr * 100:g}": top_fraction(t, fr).sum(1).tolist()
                                                                 for fr in FRACS}}, indent=1))
        report[name] = rep
        print(name, json.dumps(rep, indent=1), flush=True)
    (runs / "masks" / "confound.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
