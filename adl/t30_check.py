"""T30 / T31 input check (GPU): the conflict and audio-first prompts are what the plan says.

For the first two items of each task:
- the prompt holds two media spans, in the order the task names (video+audio or audio+video);
- an audio-first item has the same number of video and of audio tokens as the same item video-first;
- a conflict item takes its video and its audio from two clips of the same actor and sentence with
  different emotions;
- where=media zeroes both spans and where=video only the visual one (GateHooks.locate and _positions);
- the intact model answers with an option index.
Writes runs/t30_check.json; exits non-zero if a check fails.
"""
import json
import sys

import numpy as np
import torch

from . import omni
from .evaluate import load_rows, manifest_rows
from .lesion import GateHooks, media_spans
from .root import data_root
from .tasks import TASKS, option_order, parse, prompt

ROOT = data_root()
# task: per-class sample size used by scripts/run_t30.sh (0 = every row)
PLAN = {"av_emotion": 100, "av_emotion_af": 100, "conflict_emotion": 0, "conflict_emotion_af": 0,
        "conflict_emotion5": 0}


def spans_of(thinker, processor, task, row, options):
    order = option_order(task, row["id"], options)
    batch = omni.encode(thinker, processor, task.media, task.path(row), prompt(task, row, options, order))
    cfg = thinker.config
    visual = torch.tensor([cfg.image_token_index, cfg.video_token_index], device=batch["input_ids"].device)
    spans = media_spans(thinker, batch["input_ids"])
    kinds = ["video" if bool(torch.isin(batch["input_ids"][0, lo], visual)) else "audio" for lo, _ in spans]
    return batch, order, spans, kinds


def main():
    thinker, processor = omni.load()
    mask = np.load(ROOT / "runs/masks/B_media_excl/target_1.npy")
    report, checks = {}, {}
    rows, options = {}, {}
    for name, k in PLAN.items():
        task = TASKS[name]
        every = manifest_rows(ROOT, task)
        options[name] = task.options(every)
        rows[name] = load_rows(every, "test", task, k)
        report[name] = {"n_items": len(rows[name]), "options": len(options[name])}
    checks["same_items_av"] = [r["id"] for r in rows["av_emotion"]] == [r["id"] for r in rows["av_emotion_af"]]
    checks["same_items_conflict"] = [r["id"] for r in rows["conflict_emotion"]] == \
                                    [r["id"] for r in rows["conflict_emotion_af"]]
    checks["n_items"] = [len(rows[n]) for n in PLAN] == [600, 600, 600, 600, 400]
    lengths = {}
    for name in PLAN:
        task = TASKS[name]
        for r in rows[name][:2]:
            batch, order, spans, kinds = spans_of(thinker, processor, task, r, options[name])
            n = {k: hi - lo for (lo, hi), k in zip(spans, kinds)}
            lengths[name, r["id"]] = n
            key = f"{name}|{r['id']}"
            checks[f"{key}|two_spans_in_order"] = kinds == task.media.split("+")
            zeroed = {}
            for where in ("media", "video"):
                h = GateHooks(thinker, mask, where)
                h.locate(batch["input_ids"], task.n_media())
                pos = h._positions(batch["input_ids"].shape[1])
                zeroed[where] = sorted((s.start, s.stop) for s in pos)
            checks[f"{key}|media_zeroes_both_spans"] = zeroed["media"] == sorted(spans)
            checks[f"{key}|video_zeroes_visual_span"] = zeroed["video"] == [s for s, k in zip(spans, kinds) if k == "video"]
            text = omni.generate(thinker, processor, batch)[0]
            pred = parse(task, text, options[name], order)
            checks[f"{key}|answers_with_an_option"] = pred is not None
            if name.startswith("conflict"):
                lab = r["labels"]
                checks[f"{key}|two_clips_same_actor_sentence"] = (
                    r["video_id"] != r["audio_id"] and lab["face_emotion"] != lab["voice_emotion"]
                    and r["video_id"].split("_")[:2] == r["audio_id"].split("_")[:2]
                    and r["video_id"].split("_")[2] == lab["face_emotion"]
                    and r["audio_id"].split("_")[2] == lab["voice_emotion"])
            report[key] = {"n_input": int(batch["input_ids"].shape[1]), "spans": spans, "kinds": kinds,
                           "raw": text, "pred": pred, "order": order}
    for (name, item), n in lengths.items():
        if name.endswith("_af"):
            checks[f"{name}|{item}|same_token_counts_as_video_first"] = n == lengths[name[:-3], item]
    out = ROOT / "runs/t30_check.json"
    out.write_text(json.dumps({"pass": all(checks.values()), "checks": checks, "report": report}, indent=1))
    bad = [k for k, v in checks.items() if not v]
    print(f"{len(checks)} checks, {len(bad)} failed -> {out}")
    for k in bad:
        print("  FAILED", k)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    omni.run_main(main)
