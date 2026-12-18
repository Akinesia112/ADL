"""T11 / T12 E1: attribution scores, an estimate of how much zeroing each gate neuron lowers the right answer.

For one item, m is the log probability of the correct option's index among the option indices
(adl.answer.AnswerScore). Zeroing neuron i changes m by about -sum_t g_it * dm/dg_it to first order, so
a_i = sum_t g_it * dm/dg_it estimates the drop. It is summed separately over three position groups:
before the media, the media span, and after it (question, options, answer header).
    python -m adl.attribute --task face_emotion --split loc --per-class 50 --tag t11
With --metric answers, m is the log odds of answering with an option index at all (T18: refusals).
Output: runs/<tag>/attr/<task>.<split>/attr.npy (n, 3, 28, 18944) float32, m.npy, done.npy, meta.json.
Resumable: items marked in done.npy are skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import omni
from .answer import AnswerScore
from .evaluate import load_rows, manifest_rows
from .lesion import media_spans
from .root import data_root
from .tasks import TASKS, option_order, prompt

GROUPS = ("pre", "media", "post")


class GateGrads:
    """Makes every gate_proj output a leaf that keeps its gradient."""

    def __init__(self, thinker):
        self.acts = [None] * omni.N_LAYERS
        self.handles = [l.mlp.gate_proj.register_forward_hook(self._hook(i))
                        for i, l in enumerate(thinker.model.layers)]

    def _hook(self, layer):
        def hook(_m, _i, out):
            out = out.detach().requires_grad_(True)
            self.acts[layer] = out
            return out
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--split", default="loc")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--tag", default="t11")
    ap.add_argument("--root", help="data root (default: $ADL_ROOT)")
    ap.add_argument("--metric", choices=("correct", "answers"), default="correct",
                    help="correct: log P(right index); answers: log odds of answering with an index at all, T18")
    a = ap.parse_args()
    a.root = a.root or data_root()

    task = TASKS[a.task]
    all_rows = manifest_rows(a.root, task)
    options = task.options(all_rows)
    assert task.numbered and len(options) <= 99
    rows = load_rows(all_rows, a.split, task, a.per_class)
    name = task.name if a.metric == "correct" else f"{task.name}_{a.metric}"
    out = Path(a.root) / "runs" / a.tag / "attr" / f"{name}.{a.split}"
    meta = {"task": task.name, "split": a.split, "metric": a.metric, "ids": [r["id"] for r in rows],
            "labels": [r["labels"] for r in rows], "actors": [r["actor"] for r in rows], "groups": GROUPS}
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        assert json.loads((out / "meta.json").read_text())["ids"] == meta["ids"], "item list changed"
    else:
        (out / "meta.json").write_text(json.dumps(meta))
    shape = (len(rows), len(GROUPS), omni.N_LAYERS, omni.N_GATE)
    attr = np.lib.format.open_memmap(out / "attr.npy", mode="r+" if (out / "attr.npy").exists() else "w+",
                                     dtype=np.float32, shape=shape)
    done = np.load(out / "done.npy") if (out / "done.npy").exists() else np.zeros(len(rows), dtype=bool)
    m_all = np.load(out / "m.npy") if (out / "m.npy").exists() else np.full(len(rows), np.nan, np.float32)
    print(f"{task.name} {a.split}: {len(rows)} items, {int(done.sum())} done", flush=True)

    thinker, processor = omni.load()
    thinker.requires_grad_(False)
    score = AnswerScore(processor.tokenizer, len(options), thinker.device)
    grads = GateGrads(thinker)
    for i, r in enumerate(rows):
        if done[i]:
            continue
        order = option_order(task, r["id"], options)
        batch = omni.encode(thinker, processor, task.media, task.path(r), prompt(task, r, options, order))
        (lo, hi), = media_spans(thinker, batch["input_ids"])  # one media item
        m = (score(thinker, batch, order.index(r["labels"][task.label]) + 1) if a.metric == "correct"
             else score.answers(thinker, batch))
        m.backward()
        for layer, g in enumerate(grads.acts):
            ag = (g.detach().float() * g.grad.float())[0]
            for k, span in enumerate([slice(0, lo), slice(lo, hi), slice(hi, None)]):
                attr[i, k, layer] = ag[span].sum(0).cpu().numpy()
        grads.acts = [None] * omni.N_LAYERS
        m_all[i], done[i] = m.item(), True
        if i % 50 == 0 or i == len(rows) - 1:
            attr.flush()
            np.save(out / "m.npy", m_all)
            np.save(out / "done.npy", done)
            print(f"{i + 1}/{len(rows)} m={m.item():.3f} n_input={batch['input_ids'].shape[1]} "
                  f"media={hi - lo} peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    grads.remove()


if __name__ == "__main__":
    omni.run_main(main)
