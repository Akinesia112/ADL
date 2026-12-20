"""T27d pre-flight, CPU only: run on the GPU host after adl.manifest, before scripts/run_sweep.sh.

1. The host's manifests pick exactly the test items of the committed 1% / 5% runs, so the new sizes
   line up with them and with the committed baseline, and every media file of those items is on disk.
2. Every item encodes on the CPU as adl.evaluate will encode it: the option order and the prompt length
   in tokens equal the committed run's, and the prompt holds one media span per media input. A missing
   decoder or a changed preprocessing library fails here instead of turning GPU runs into error rows.
3. Every mask the sweep reads is in $ADL_ROOT/runs/masks with the size masks.json records.
    CUDA_VISIBLE_DEVICES= python -m adl.sweep_check [--sizes 0.01 0.1 0.25 0.5 1 2 10 20 50]
"""
import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoConfig, Qwen2_5OmniProcessor

from . import omni
from .evaluate import load_rows, manifest_rows
from .lesion import media_spans
from .root import data_root
from .tasks import TASKS, option_order, prompt

T8 = dict(zip(["scene", "object", "face_emotion", "voice_emotion", "face_sex", "voice_sex", "voice_sentence",
               "face_age", "voice_age"], [15, 10, 100, 100, 75, 75, 10, 50, 50]))
FAMILIES = ["A_media_spec", "B_media_excl", "C_media_excl2"]
REFERENCE = Path(__file__).resolve().parent.parent / "results/runs/t14_test_media_B_media_excl_target_5"


def cpu_thinker():
    """What omni.encode and lesion.media_spans read from the model, without loading its weights."""
    return SimpleNamespace(device="cpu", dtype=torch.bfloat16,
                           config=AutoConfig.from_pretrained(omni.MODEL).thinker_config)


def encode_problems(task, rows, options, ref, thinker, processor):
    """Encode every row as adl.evaluate does; list how each differs from its committed record."""
    problems = []
    for r in rows:
        rec, order = ref[r["id"]], option_order(task, r["id"], options)
        try:
            ids = omni.encode(thinker, processor, task.media, task.path(r), prompt(task, r, options, order))["input_ids"]
        except Exception as e:  # adl.evaluate would write this item as an error row
            problems.append(f"{r['id']}: {e!r}")
            continue
        n_spans = len(media_spans(thinker, ids))
        if order != rec["order"] or ids.shape[1] != rec.get("n_input") or n_spans != task.n_media():
            problems.append(f"{r['id']}: order {order == rec['order']}, tokens {ids.shape[1]} "
                            f"(committed {rec.get('n_input')}), media spans {n_spans}")
    return problems


def mask_problems(root, sizes):
    problems = []
    for X in FAMILIES:
        info = json.loads((root / "runs/masks" / X / "masks.json").read_text())
        for r in sizes:
            n = info["fracs"][r]["n"]
            for stem in [f"target_{r}"] + [f"random_{r}_s{s}" for s in range(3)]:
                p = root / "runs/masks" / X / f"{stem}.npy"
                m = np.load(p) if p.exists() else None
                if m is None or m.shape != (28, 18944) or m.sum() != n:
                    problems.append(f"{X}/{stem}: " + ("missing" if m is None else f"shape {m.shape} n {m.sum()} != {n}"))
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.01", "0.1", "0.25", "0.5", "1", "2", "10", "20", "50"])
    a = ap.parse_args()
    root, bad = data_root(), []
    thinker, processor = cpu_thinker(), Qwen2_5OmniProcessor.from_pretrained(omni.MODEL)
    for name, k in T8.items():
        task = TASKS[name]
        all_rows = manifest_rows(root, task)
        rows, options = load_rows(all_rows, "test", task, k), task.options(all_rows)
        ref = {(rec := json.loads(line))["id"]: rec for line in open(REFERENCE / f"{name}.test.jsonl")}
        got = {r["id"] for r in rows}
        missing = [p for r in rows for p in np.atleast_1d(task.path(r)) if not os.path.exists(p)]
        if got != set(ref) or missing:
            bad.append(name)
            print(f"BAD {name:15s} items {len(got)} (committed {len(ref)}, {len(got ^ set(ref))} differ), "
                  f"missing files {len(missing)}")
            continue
        t0 = time.time()
        problems = encode_problems(task, rows, options, ref, thinker, processor)
        sec = (time.time() - t0) / len(rows)
        bad += [name] if problems else []
        print(f"{'BAD' if problems else 'ok '} {name:15s} {len(rows)} items match the committed run; "
              f"encode {sec:.3f} s/item; {len(problems)} differ" + "".join(f"\n      {p}" for p in problems[:5]),
              flush=True)
    for p in mask_problems(root, a.sizes):
        bad.append(p)
        print(f"BAD mask {p}")
    print("SWEEP_CHECK_OK" if not bad else f"SWEEP_CHECK_FAILED {bad}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
