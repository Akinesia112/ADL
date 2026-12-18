"""T0 + T1: load the Thinker, run one image, one audio clip and one silent video, then check the hooks.

Writes runs/smoke.json and exits non-zero if any check fails.
"""
import json
import sys
import time
from pathlib import Path

import torch

from . import omni
from .lesion import GateHooks, empty_mask
from .root import data_root
from .tasks import TASKS, option_order, prompt

ROOT = data_root()


def first(manifest, split="val"):
    rows = [json.loads(line) for line in open(manifest)]
    return rows, next(r for r in rows if r["split"] == split)


def run(thinker, processor, task_name, rows, row):
    task = TASKS[task_name]
    options = task.options(rows)
    order = option_order(task, row["id"], options)
    batch = omni.encode(thinker, processor, task.media, task.path(row), prompt(task, row, options, order))
    return batch, omni.generate(thinker, processor, batch)


def main():
    places, scene_row = first(ROOT / "data/manifests/places.jsonl")
    clips, clip = first(ROOT / "data/manifests/cremad.jsonl")
    t = time.time()
    thinker, processor = omni.load()
    report = {"gpu": torch.cuda.get_device_name(0), "load_sec": round(time.time() - t, 1),
              "n_layers": len(thinker.model.layers),
              "gate_width": thinker.model.layers[0].mlp.gate_proj.out_features,
              "weights_gb": round(torch.cuda.memory_allocated() / 2**30, 2), "t0": {}}
    checks = {"layout": report["n_layers"] == omni.N_LAYERS and report["gate_width"] == omni.N_GATE}

    for task_name, rows, row in [("scene", places, scene_row), ("voice_emotion", clips, clip),
                                 ("face_emotion", clips, clip)]:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        batch, (text, new, _) = run(thinker, processor, task_name, rows, row)
        report["t0"][task_name] = {"id": row["id"], "answer": text, "n_input": batch["input_ids"].shape[1],
                                   "sec": round(time.time() - t, 2),
                                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        checks[f"t0_{task_name}_answers"] = bool(text.strip())

    _, (text_a, new_a, logit_a) = run(thinker, processor, "voice_emotion", clips, clip)
    _, (text_b, new_b, logit_b) = run(thinker, processor, "voice_emotion", clips, clip)
    checks["t1_repeat_identical"] = torch.equal(new_a, new_b) and torch.equal(logit_a, logit_b)
    with GateHooks(thinker) as h:
        _, (text_h, new_h, logit_h) = run(thinker, processor, "voice_emotion", clips, clip)
    checks["t1a_empty_mask_identical"] = torch.equal(new_a, new_h) and torch.equal(logit_a, logit_h)
    checks["t1c_every_layer_every_step"] = set(h.calls) == {len(new_h)}
    mask = empty_mask()
    mask[14] = True
    with GateHooks(thinker, mask):
        _, (text_z, _, logit_z) = run(thinker, processor, "voice_emotion", clips, clip)
    report["t1"] = {"answer": text_a, "hook_calls_per_layer": sorted(set(h.calls)), "new_tokens": len(new_h),
                    "layer14_zeroed_answer": text_z,
                    "layer14_max_logit_change": float((logit_z - logit_a).abs().max())}
    checks["t1b_zeroing_changes_logits"] = report["t1"]["layer14_max_logit_change"] > 0
    report["checks"] = checks
    report["pass"] = all(checks.values())
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "runs/smoke.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    omni.run_main(main)
