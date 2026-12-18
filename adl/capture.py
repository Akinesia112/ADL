"""Record per-item gate_proj statistics in one prefill pass (input for T4 to T6).

For every item and every one of the 28 x 18944 gate neurons it stores
    mean   mean activation over valid prompt tokens   (Welch t, Honarmand)
    last   activation at the last prompt token
    modal  mean activation over the image/audio/video tokens
    pos    count of valid tokens with activation > 0  (firing probability, Zhao)
plus n_valid per item. "Valid" drops special tokens but keeps the media placeholder tokens.

Output: runs/<tag>/acts/<task>.<split>/{mean,last,modal,pos}.npy, n_valid.npy, done.npy, meta.json.
Resumable: items marked in done.npy are skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import omni
from .evaluate import load_rows, manifest_rows
from .root import data_root
from .tasks import TASKS, option_order, prompt

STATS = {"mean": np.float16, "last": np.float16, "modal": np.float16, "pos": np.uint16}


def open_arrays(out, n):
    out.mkdir(parents=True, exist_ok=True)
    shape = (n, omni.N_LAYERS, omni.N_GATE)
    arrays = {}
    for name, dtype in STATS.items():
        path = out / f"{name}.npy"
        mode = "r+" if path.exists() else "w+"
        arrays[name] = np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)
    for name, dtype in {"n_valid": np.int32, "done": bool}.items():
        path = out / f"{name}.npy"
        arrays[name] = np.load(path) if path.exists() else np.zeros(n, dtype=dtype)
    return arrays


class Recorder:
    """Reduces each gate_proj output to the four per-item statistics inside the hook, so a long
    video prompt never holds all 28 layers' full activations at once (that ran out of budget)."""

    def __init__(self, thinker):
        self.stats = [None] * omni.N_LAYERS
        self.valid = self.modal = None  # bool masks over prompt positions, set before each forward
        self.handles = [l.mlp.gate_proj.register_forward_hook(self._hook(i))
                        for i, l in enumerate(thinker.model.layers)]

    def _hook(self, layer):
        def hook(_m, _i, out):
            x = out[0]
            v = x[self.valid].float()
            self.stats[layer] = {"mean": v.mean(0), "last": x[-1].float(),
                                 "modal": x[self.modal].float().mean(0), "pos": (v > 0).sum(0)}
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--split", default="loc")
    ap.add_argument("--per-class", type=int, default=0)
    ap.add_argument("--correct-from", help="predictions .jsonl; keep only items answered correctly")
    ap.add_argument("--tag", default="acts")
    ap.add_argument("--root", help="data root (default: $ADL_ROOT)")
    a = ap.parse_args()
    a.root = a.root or data_root()

    task = TASKS[a.task]
    all_rows = manifest_rows(a.root, task)
    options = task.options(all_rows)
    rows = load_rows(all_rows, a.split, task, a.per_class)
    if a.correct_from:
        correct = {r["id"] for r in map(json.loads, open(a.correct_from)) if r["pred"] == r["label"]}
        rows = [r for r in rows if r["id"] in correct]
    out = Path(a.root) / "runs" / a.tag / "acts" / f"{task.name}.{a.split}"
    meta = {"task": task.name, "split": a.split, "ids": [r["id"] for r in rows],
            "labels": [r["labels"] for r in rows], "actors": [r["actor"] for r in rows],
            "correct_from": a.correct_from}
    if (out / "meta.json").exists():
        assert json.loads((out / "meta.json").read_text())["ids"] == meta["ids"], "item list changed"
    else:
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text(json.dumps(meta))
    arr = open_arrays(out, len(rows))
    print(f"{task.name} {a.split}: {len(rows)} items, {int(arr['done'].sum())} done", flush=True)

    thinker, processor = omni.load()
    cfg = thinker.config
    media_ids = torch.tensor([cfg.audio_token_index, cfg.image_token_index, cfg.video_token_index],
                             device=thinker.device)
    special = torch.tensor(sorted(set(processor.tokenizer.all_special_ids)), device=thinker.device)
    rec = Recorder(thinker)
    for i, r in enumerate(rows):
        if arr["done"][i]:
            continue
        order = option_order(task, r["id"], options)
        batch = omni.encode(thinker, processor, task.media, task.path(r), prompt(task, r, options, order))
        ids = batch["input_ids"][0]
        rec.modal = torch.isin(ids, media_ids)
        rec.valid = ~torch.isin(ids, special) | rec.modal
        with torch.inference_mode():
            thinker(**batch, use_audio_in_video=False)
        for layer, st in enumerate(rec.stats):
            for name, value in st.items():
                arr[name][i, layer] = value.cpu().numpy()
        arr["n_valid"][i] = int(rec.valid.sum())
        arr["done"][i] = True
        if i % 100 == 0 or i == len(rows) - 1:
            for name in STATS:
                arr[name].flush()
            np.save(out / "n_valid.npy", arr["n_valid"])
            np.save(out / "done.npy", arr["done"])
            print(f"{i + 1}/{len(rows)} n_input={len(ids)} modal={int(rec.modal.sum())}", flush=True)
    rec.remove()


if __name__ == "__main__":
    omni.run_main(main)
