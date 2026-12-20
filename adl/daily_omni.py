"""T27c: Daily-Omni, 1,197 four-option questions on 684 YouTube clips (30 s or 60 s) with their sound,
for the intact model and under neuron masks.

Input follows the benchmark's own Qwen2.5-Omni script (test_model/Qwen2.5-Omni/testmodel.py, input mode
"all"): the same system prompt, the video and its .wav as two items without use_audio_in_video, the same
question text, greedy decoding, and the first A-D letter of the reply. One difference: video frames are
decoded with PyAV at 2 fps (adl.omni.video_frames), not by the script's reader.

    python -m adl.daily_omni --tag t27_base
    python -m adl.daily_omni --tag t27 --masks a.npy b.npy --where media
--limit N runs only the first N questions (smoke test). Output: runs/<tag>[_<mask dir>_<mask stem>]/daily_omni.jsonl
and daily_omni.summary.json. Resumable: questions already in the output file are skipped.
"""
import argparse
import contextlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import torch

from . import omni
from .lesion import WHERE, GateHooks, media_spans
from .root import data_root

LETTERS = "ABCD"


def segment_vision_attention():
    """Make the vision encoder attend within each cu_seqlens segment (one frame pair or one window), with
    segments of equal length batched. The stock SDPA path builds a dense (patches x patches) mask over
    the whole clip, which asks for ~250 GB on a 60 s clip. Attention never crosses segments, so this is
    the same computation."""
    import torch.nn.functional as F
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as m

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
        n = hidden_states.shape[0]
        q, k, v = (proj(hidden_states).reshape(n, self.num_heads, -1) for proj in (self.q, self.k, self.v))
        q = m.apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0).transpose(0, 1)
        k = m.apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0).transpose(0, 1)
        v = v.transpose(0, 1)  # (heads, n, head_dim)
        out = torch.empty_like(q)
        starts = defaultdict(list)
        bounds = cu_seqlens.tolist()
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if hi > lo:
                starts[hi - lo].append(lo)
        for length, lo in starts.items():
            idx = (torch.tensor(lo, device=q.device)[:, None] + torch.arange(length, device=q.device)).flatten()
            seg = [t[:, idx].reshape(t.shape[0], len(lo), length, -1).transpose(0, 1) for t in (q, k, v)]
            o = F.scaled_dot_product_attention(*seg)  # (segments, heads, length, head_dim)
            out[:, idx] = o.transpose(0, 1).reshape(q.shape[0], -1, q.shape[-1])
        return self.proj(out.transpose(0, 1).reshape(n, -1))

    m.Qwen2_5OmniVisionSdpaAttention.forward = forward


def video_frames(path, fps=omni.VIDEO_FPS):
    """adl.omni.video_frames, but only the kept frames are converted to images: the same frames, faster."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        frames = list(container.decode(stream))
        step = float(stream.average_rate) / fps
    return [frames[int(round(t))].to_image() for t in np.arange(0, len(frames), step) if int(round(t)) < len(frames)]


def questions(root):
    """Every question of qa.json, in file order; the id is the position in the file."""
    d = Path(root) / "data/daily_omni"
    out = []
    for i, q in enumerate(json.load(open(d / "qa.json"))):
        v = d / "Videos" / q["video_id"]
        out.append({"id": f"{i:04d}", "video_id": q["video_id"], "question": q["Question"], "choices": q["Choice"],
                    "answer": q["Answer"], "type": q["Type"], "duration": q["video_duration"],
                    "category": q["video_category"],
                    "paths": (str(v / f"{q['video_id']}_video.mp4"), str(v / f"{q['video_id']}_audio.wav"))})
    return out


def prompt(q):
    """Verbatim from the benchmark script, including the Python list repr of the choices."""
    return f"""
Your task is to accurately answer multiple-choice questions based on the given video and audio together.
Select the single most accurate answer from the given choices.
Question: {q['question']}
Choices: {q['choices']}
Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.
"""


def letter(text):
    """The benchmark's extract_choice_letter."""
    s = text.strip()
    if s and s[0] in LETTERS:
        return s[0]
    m = re.search(r"\b([ABCD])\b", s)
    return m.group(1) if m else None


def records(out):
    """The last record of each question: a retried question replaces its earlier error."""
    if not out.exists():
        return []
    return list({r["id"]: r for r in map(json.loads, open(out))}.values())


def run(thinker, processor, rows, out, letter_ids, hooks=None):
    done = {r["id"] for r in records(out) if "error" not in r}  # questions that errored are retried
    todo = [q for q in rows if q["id"] not in done]
    print(f"{out.parent.name}: {len(rows)} questions, {len(todo)} to run", flush=True)
    with open(out, "a") as f:
        for i, q in enumerate(todo):
            rec = {"id": q["id"], "label": q["answer"]}
            t0 = time.time()
            try:
                batch = omni.encode(thinker, processor, "video+audio", q["paths"], prompt(q))
                if hooks is not None:
                    hooks.locate(batch["input_ids"], 2)
                text, new, logits = omni.generate(thinker, processor, batch, max_new_tokens=10)
            except (torch.OutOfMemoryError, AssertionError):  # a failed hook check is a bug, not a bad file
                raise
            except RuntimeError as e:  # a CUDA error breaks every later question too, so stop instead
                if "CUDA" in str(e):
                    raise
                rec.update(pred=None, error=repr(e))
            except Exception as e:  # unreadable media file: record it and keep going
                rec.update(pred=None, error=repr(e))
            else:
                opt = logits[letter_ids]
                (vlo, vhi), (alo, ahi) = media_spans(thinker, batch["input_ids"])  # video, then audio
                rec.update(pred=letter(text), raw=text, n_new=len(new), n_input=batch["input_ids"].shape[1],
                           n_video=vhi - vlo, n_audio=ahi - alo,
                           option_logits={c: round(float(x), 4) for c, x in zip(LETTERS, opt)},
                           logit_pred=LETTERS[int(opt.argmax())], sec=round(time.time() - t0, 2),
                           peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(todo)} {rec.get('sec', 0):.1f}s n_input={rec.get('n_input')} "
                      f"peak={rec.get('peak_gb')}GB {rec.get('raw', rec.get('error'))!r}", flush=True)


def summarize(out, rows):
    """Scores only the questions in `rows`, so records from another question list never count."""
    meta = {q["id"]: q for q in rows}
    recs = [r for r in records(out) if r["id"] in meta]
    s = {"n": len(recs), "accuracy": float(np.mean([r["pred"] == r["label"] for r in recs])),
         "logit_accuracy": float(np.mean([r.get("logit_pred") == r["label"] for r in recs])),
         "invalid_rate": float(np.mean([r["pred"] is None for r in recs])),
         "errors": sum("error" in r for r in recs),
         "pred_share": {c: float(np.mean([r["pred"] == c for r in recs])) for c in LETTERS},
         "sec_per_item": float(np.mean([r["sec"] for r in recs if "sec" in r] or [0])),
         "peak_mem_gb": max((r["peak_gb"] for r in recs if "peak_gb" in r), default=None)}
    for key in ("type", "duration"):
        groups = defaultdict(list)
        for r in recs:
            groups[meta[r["id"]][key]].append(r["pred"] == r["label"])
        s[f"by_{key}"] = {k: [len(v), float(np.mean(v))] for k, v in sorted(groups.items())}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", nargs="*", default=[], help=".npy bool arrays (28, 18944); none = intact model")
    ap.add_argument("--where", default="media", choices=WHERE, help="token positions the masks are zeroed at")
    ap.add_argument("--tag", default="t27_base")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--root", help="data root (default: $ADL_ROOT)")
    a = ap.parse_args()
    a.root = a.root or data_root()
    rows = questions(a.root)[:a.limit]

    segment_vision_attention()
    omni.video_frames = video_frames  # adl.omni.media_item looks it up at call time
    thinker, processor = omni.load()
    # Decoding reads only the last position's logits; the full (tokens x 152k) logits of an 18k-token
    # prompt take 5+ GB. Same outputs, less memory.
    thinker.lm_head.register_forward_pre_hook(lambda _m, args: (args[0][:, -1:],))
    letter_ids = [processor.tokenizer.convert_tokens_to_ids(c) for c in LETTERS]
    assert len(set(letter_ids)) == 4 and processor.tokenizer.unk_token_id not in letter_ids, letter_ids
    for mask in a.masks or [None]:
        tag = f"{a.tag}_{Path(mask).parent.name}_{Path(mask).stem}" if mask else a.tag  # random_5_s0 is in A and B
        if mask and a.where != "media":  # resume skips finished ids, so other positions need their own folder
            tag += f"_{a.where}"
        hooks = GateHooks(thinker, np.load(mask), a.where) if mask else None
        out = Path(a.root) / "runs" / tag / "daily_omni.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with hooks or contextlib.nullcontext():
            run(thinker, processor, rows, out, letter_ids, hooks)
        s = summarize(out, rows)
        s.update(tag=tag, mask=mask, where=a.where if mask else None, gpu=torch.cuda.get_device_name(0))
        out.with_suffix(".summary.json").write_text(json.dumps(s, indent=1))
        print(f"  -> {tag}: acc {s['accuracy']:.3f} logit {s['logit_accuracy']:.3f} "
              f"invalid {s['invalid_rate']:.3f} errors {s['errors']}", flush=True)


if __name__ == "__main__":
    omni.run_main(main)
