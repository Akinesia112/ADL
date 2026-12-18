"""T14 hook check: masks zeroed only on the media tokens (or only after them) touch exactly those positions.

For one video, one audio and one image item, with the B_attr 1% mask:
- media tokens are contiguous;
- where=all gives the same logits as the T1-T13 hook (zero every position);
- where=media leaves the logits before the media unchanged and changes them from the media on;
- where=post leaves the logits up to the end of the media unchanged and changes them after it;
- generate's first-step logits equal a full forward's last-position logits under the same hooks;
- option_logprobs (a teacher-forced forward one token longer than the prompt) runs and sums to 1.
Writes runs/t14_where_check.json; exits non-zero if a check fails.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import omni
from .answer import AnswerScore
from .evaluate import manifest_rows
from .lesion import GateHooks, media_spans
from .root import data_root
from .tasks import TASKS, option_order, prompt

ROOT = data_root()


class OldHooks(GateHooks):
    """The T1-T13 hook, verbatim: zero every position."""

    def _hook(self, layer):
        def hook(_module, _inputs, out):
            out[..., self.index[layer]] = 0
            return out
        return hook


def logits(thinker, batch):
    """Logits at every position, on the CPU: one (n_input, vocab) copy per call would not fit the GPU budget."""
    with torch.inference_mode():
        return thinker(**batch, use_audio_in_video=False).logits[0].cpu().float()


def main():
    thinker, processor = omni.load()
    mask = np.load(ROOT / "runs/masks/B_attr/target_1.npy")
    report, checks = {}, {}
    for name in ["face_emotion", "voice_emotion", "scene"]:
        task = TASKS[name]
        rows = manifest_rows(ROOT, task)
        r = next(x for x in rows if x["split"] == "val")
        options = task.options(rows)
        order = option_order(task, r["id"], options)
        batch = omni.encode(thinker, processor, task.media, task.path(r), prompt(task, r, options, order))
        (lo, hi), = media_spans(thinker, batch["input_ids"])  # one media item
        n = batch["input_ids"].shape[1]
        base = logits(thinker, batch)
        out = {}
        for where in ["all", "media", "post"]:
            with GateHooks(thinker, mask, where) as h:
                h.locate(batch["input_ids"])
                out[where] = logits(thinker, batch)
                first = omni.generate(thinker, processor, batch)[2].cpu()
                if task.numbered and len(order) > 9:
                    lp = AnswerScore(processor.tokenizer, len(order), thinker.device).option_logprobs(thinker, batch)
                    checks[f"{name}_{where}_option_p_sums_to_1"] = bool(abs(sum(np.exp(list(lp.values()))) - 1) < 1e-3)
            checks[f"{name}_{where}_generate_matches_forward"] = \
                float((first - out[where][-1]).abs().max()) < 0.05 * float(out[where][-1].abs().max())
        with OldHooks(thinker, mask):
            old = logits(thinker, batch)
        diff = lambda a, b: float((a - b).abs().max()) if len(a) else 0.0
        report[name] = {"n_input": n, "media": [lo, hi],
                        "all_vs_old": diff(out["all"], old),
                        "media_before_span": diff(out["media"][:lo], base[:lo]),
                        "media_from_span": diff(out["media"][lo:], base[lo:]),
                        "post_up_to_span_end": diff(out["post"][:hi], base[:hi]),
                        "post_after_span": diff(out["post"][hi:], base[hi:]),
                        "last_position_change": {w: diff(out[w][-1], base[-1]) for w in out}}
        rep = report[name]
        checks[f"{name}_all_equals_old_hook"] = rep["all_vs_old"] == 0.0
        checks[f"{name}_media_spares_before"] = rep["media_before_span"] == 0.0
        checks[f"{name}_media_changes_from_span"] = rep["media_from_span"] > 0
        checks[f"{name}_post_spares_up_to_span_end"] = rep["post_up_to_span_end"] == 0.0
        checks[f"{name}_post_changes_after"] = rep["post_after_span"] > 0
    report["checks"] = checks
    report["pass"] = all(checks.values())
    (ROOT / "runs/t14_where_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    omni.run_main(main)
