"""Run tasks on one split, for the intact model and/or under neuron masks; write per-item predictions.

One process loads the model once and loops over masks x tasks:
    python -m adl.evaluate --tasks scene voice_emotion --split val --tag sweep --masks a.npy b.npy
--where media zeroes the masks only on the media tokens, --where post only after them (adl.lesion).
Output: runs/<tag>[_<mask stem>]/<task>.<split>.jsonl and .summary.json.
Resumable: items already in an output file are skipped, so a crashed run continues where it stopped.
"""
import argparse
import contextlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

from . import omni
from .answer import AnswerScore
from .lesion import WHERE, GateHooks
from .root import data_root
from .tasks import TASKS, option_order, parse, prompt


def manifest_rows(root, task):
    return [json.loads(line) for line in open(Path(root) / "data/manifests" / f"{task.manifest_name()}.jsonl")]


def load_rows(all_rows, split, task, per_class, skip=0):
    # rows whose label has no option are skipped (RAVDESS neutral clips have no intensity)
    rows = [r for r in all_rows if r["split"] == split and (not task.choices or r["labels"][task.label] in task.choices)]
    if not per_class:
        return rows
    groups = defaultdict(list)
    for r in rows:
        groups[r["labels"][task.label]].append(r)
    picked = []
    for value in sorted(groups):
        g = sorted(groups[value], key=lambda r: r["id"])
        random.Random(f"{task.key}|{value}").shuffle(g)
        picked += g[skip:skip + per_class]
    return picked


def summarize(path, n_options, ids):
    """Scores only the items in `ids`, so records left over from an older sample never count."""
    recs = [r for r in map(json.loads, open(path)) if r["id"] in ids]
    by_label = defaultdict(list)
    for r in recs:
        by_label[r["label"]].append(r["pred"] == r["label"])
    correct = sum(r["pred"] == r["label"] for r in recs)
    s = {"n": len(recs), "accuracy": correct / len(recs),
         "balanced_accuracy": float(np.mean([np.mean(v) for v in by_label.values()])),
         "per_class": {k: float(np.mean(v)) for k, v in sorted(by_label.items())},
         "invalid_rate": float(np.mean([r["pred"] is None for r in recs])),
         "errors": sum("error" in r for r in recs),
         "chance": 1 / n_options,
         "p_above_chance": binomtest(correct, len(recs), 1 / n_options, alternative="greater").pvalue,
         "sec_per_item": float(np.mean([r["sec"] for r in recs if "sec" in r] or [0])),
         "peak_mem_gb": max((r["peak_gb"] for r in recs if "peak_gb" in r), default=None)}
    if all("logit_pred" in r for r in recs):
        s["logit_accuracy"] = float(np.mean([r["logit_pred"] == r["label"] for r in recs]))
    return s


def run_task(thinker, processor, task, rows, options, out, digit_ids, hooks=None):
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{out.parent.name}/{task.name}: {len(rows)} items, {len(todo)} to run, {len(options)} options", flush=True)
    with open(out, "a") as f:
        for i, r in enumerate(todo):
            order = option_order(task, r["id"], options)
            rec = {"id": r["id"], "label": r["labels"][task.label], "order": order}
            t0 = time.time()
            try:
                batch = omni.encode(thinker, processor, task.media, task.path(r), prompt(task, r, options, order))
                if hooks is not None:
                    hooks.locate(batch["input_ids"], task.n_media())
                text, new, logits = omni.generate(thinker, processor, batch)
            except (torch.OutOfMemoryError, AssertionError):  # a failed hook check is a bug, not a bad file
                raise
            except Exception as e:  # unreadable media file: record it and keep going
                rec.update(pred=None, error=repr(e))
            else:
                rec.update(pred=parse(task, text, options, order), raw=text, n_new=len(new),
                           n_input=batch["input_ids"].shape[1], sec=time.time() - t0,
                           gpu=torch.cuda.get_device_name(0),
                           peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
                if task.numbered and len(order) <= 9:
                    opt = logits[digit_ids[:len(order)]]
                    rec["logit_pred"] = order[int(opt.argmax())]
                    rec["option_logits"] = {v: round(float(x), 4) for v, x in zip(order, opt)}
                elif task.numbered:  # two-digit indices: per-option log P, one extra forward per leading digit
                    with torch.inference_mode():
                        lp = AnswerScore(processor.tokenizer, len(order), thinker.device).option_logprobs(thinker, batch)
                    rec["option_logits"] = {order[int(k) - 1]: round(v, 4) for k, v in lp.items()}
                    rec["logit_pred"] = max(rec["option_logits"], key=rec["option_logits"].get)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(todo)} {rec.get('sec', 0):.2f}s {rec.get('raw', rec.get('error'))!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True, choices=sorted(TASKS))
    ap.add_argument("--split", default="val")
    ap.add_argument("--per-class", nargs="+", type=int, default=[0],
                    help="balanced subsample size per label, one value or one per task; 0 = all")
    ap.add_argument("--skip-per-class", nargs="+", type=int, default=[0],
                    help="per label, skip this many items of the fixed order first (fresh items, T19)")
    ap.add_argument("--masks", nargs="*", default=[], help=".npy bool arrays (28, 18944); none = intact model")
    ap.add_argument("--where", default="all", choices=WHERE, help="token positions the masks are zeroed at")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--root", help="data root (default: $ADL_ROOT)")
    a = ap.parse_args()
    a.root = a.root or data_root()
    per_class = a.per_class * len(a.tasks) if len(a.per_class) == 1 else a.per_class
    skip = a.skip_per_class * len(a.tasks) if len(a.skip_per_class) == 1 else a.skip_per_class
    assert len(per_class) == len(skip) == len(a.tasks)

    jobs = []
    for name, k, s in zip(a.tasks, per_class, skip):
        task = TASKS[name]
        all_rows = manifest_rows(a.root, task)
        jobs.append((task, task.options(all_rows), load_rows(all_rows, a.split, task, k, s)))

    thinker, processor = omni.load()
    digit_ids = [processor.tokenizer.convert_tokens_to_ids(str(i)) for i in range(1, 10)]
    for mask in a.masks or [None]:
        tag = f"{a.tag}_{Path(mask).stem}" if mask else a.tag
        hooks = GateHooks(thinker, np.load(mask), a.where) if mask else None
        with hooks or contextlib.nullcontext():
            for task, options, rows in jobs:
                out = Path(a.root) / "runs" / tag / f"{task.name}.{a.split}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                run_task(thinker, processor, task, rows, options, out, digit_ids, hooks)
                s = summarize(out, len(options), {r["id"] for r in rows})
                s.update(task=task.name, split=a.split, tag=tag, mask=mask, where=a.where if mask else None,
                         gpu=torch.cuda.get_device_name(0))
                out.with_suffix(".summary.json").write_text(json.dumps(s, indent=1))
                print(f"  -> {tag}/{task.name}: acc {s['accuracy']:.3f} invalid {s['invalid_rate']:.3f}", flush=True)


if __name__ == "__main__":
    omni.run_main(main)
