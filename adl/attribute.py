"""T11 / T12 E1: attribution scores, an estimate of how much zeroing each gate neuron lowers the right answer.

For one item, m is the log probability of the correct option's index among the option indices
(AnswerScore). Zeroing neuron i changes m by about -sum_t g_it * dm/dg_it to first order, so
a_i = sum_t g_it * dm/dg_it estimates the drop. It is summed separately over three position groups:
before the media, the media span, and after it (question, options, answer header).
    python -m adl.attribute --task face_emotion --split loc --per-class 50 --tag t11
Output: runs/<tag>/attr/<task>.<split>/attr.npy (n, 3, 28, 18944) float32, m.npy, done.npy, meta.json.
Resumable: items marked in done.npy are skipped.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import omni
from .evaluate import load_rows, manifest_rows
from .tasks import TASKS, option_order, prompt

GROUPS = ("pre", "media", "post")


class AnswerScore:
    """m = log P(correct option index), restricted to strings that are valid option indices.

    Up to 9 options this is one softmax over the index digits at the answer position (the digits
    adl.evaluate reads as logit_pred). With 10 or more, the index has up to two digits: the first
    digit is scored among the possible first digits; then, with that digit teacher-forced, the next
    token is scored among "end of number" (every non-digit token pooled) and the digits that
    complete a valid index."""

    def __init__(self, tok, n_options, device):
        self.n = n_options
        self.valid = [str(i) for i in range(1, n_options + 1)]
        self.first = sorted({s[0] for s in self.valid})
        self.digit = {d: tok.convert_tokens_to_ids(d) for d in "0123456789"}
        self.device = device

    def _ids(self, digits):
        return torch.tensor([self.digit[d] for d in digits], dtype=torch.long, device=self.device)

    def __call__(self, thinker, batch, k):
        ans = str(k)
        if self.n <= 9:
            logits = thinker(**batch, use_audio_in_video=False).logits[0, -1].float()
            return torch.log_softmax(logits[self._ids(self.first)], 0)[self.first.index(ans)]
        forced = dict(batch)
        one = torch.ones((1, 1), dtype=batch["input_ids"].dtype, device=self.device)
        forced["input_ids"] = torch.cat([batch["input_ids"], one * self.digit[ans[0]]], 1)
        forced["attention_mask"] = torch.cat([batch["attention_mask"], torch.ones_like(one)], 1)
        logits = thinker(**forced, use_audio_in_video=False).logits[0, -2:].float()
        m = torch.log_softmax(logits[0, self._ids(self.first)], 0)[self.first.index(ans[0])]
        seconds = [s[1] for s in self.valid if len(s) == 2 and s[0] == ans[0]]
        non_digit = torch.ones(logits.shape[1], dtype=torch.bool, device=self.device)
        non_digit[self._ids("0123456789")] = False
        cand = torch.cat([torch.logsumexp(logits[1, non_digit], 0)[None], logits[1, self._ids(seconds)]])
        return m + torch.log_softmax(cand, 0)[0 if len(ans) == 1 else 1 + seconds.index(ans[1])]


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
    ap.add_argument("--root", default="/tmp2/rayhuang/adl")
    a = ap.parse_args()

    task = TASKS[a.task]
    all_rows = manifest_rows(a.root, task)
    options = task.options(all_rows)
    assert task.numbered and len(options) <= 99
    rows = load_rows(all_rows, a.split, task, a.per_class)
    out = Path(a.root) / "runs" / a.tag / "attr" / f"{task.name}.{a.split}"
    meta = {"task": task.name, "split": a.split, "ids": [r["id"] for r in rows],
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
    cfg = thinker.config
    media_ids = torch.tensor([cfg.audio_token_index, cfg.image_token_index, cfg.video_token_index],
                             device=thinker.device)
    grads = GateGrads(thinker)
    for i, r in enumerate(rows):
        if done[i]:
            continue
        order = option_order(task, r["id"], options)
        batch = omni.encode(thinker, processor, task.media, r[task.media], prompt(task, r, options, order))
        media = torch.isin(batch["input_ids"][0], media_ids).nonzero().flatten()
        lo, hi = int(media.min()), int(media.max()) + 1
        m = score(thinker, batch, order.index(r["labels"][task.label]) + 1)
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
