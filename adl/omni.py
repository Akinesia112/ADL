"""Load the Qwen2.5-Omni-7B Thinker (no Talker) and run one item through it."""
import os
import sys

import av
import numpy as np
import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

MODEL = "Qwen/Qwen2.5-Omni-7B"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
          "perceiving auditory and visual inputs, as well as generating text and speech.")
N_LAYERS, N_GATE = 28, 18944
VIDEO_FPS = 2.0  # Qwen2.5-Omni's default video sampling rate
RETRY_EXIT = 75  # scripts/gpu_run.sh re-queues a job that exits with this code


def run_main(main):
    """Entry point wrapper. CUDA OOM on a full card (another user took the memory) exits with
    RETRY_EXIT so gpu_run.sh re-queues the job. OOM while the card still has free memory means
    this job outgrew its own budget; retrying cannot help, so it fails."""
    try:
        main()
    except torch.OutOfMemoryError as e:
        free_gib = torch.cuda.mem_get_info()[0] / 2**30
        if free_gib > 2:
            print(f"CUDA OOM inside our own budget ({free_gib:.1f} GiB still free on the card): {e}", flush=True)
            sys.exit(1)
        print(f"CUDA OOM on a full card, asking gpu_run.sh to re-queue: {e}", flush=True)
        sys.exit(RETRY_EXIT)


def load(model=MODEL):
    """One card as gpu_run.sh picks it. With two or more visible cards (CUDA_VISIBLE_DEVICES=uuid,uuid and
    ADL_MEM_BUDGET_MB=a,b, one budget per card) the layers are split over them: each card then holds part
    of the weights and of the activations, for jobs that do not fit on one card (T28 video attribution)."""
    want = [w for w in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if w.startswith("GPU-")]
    for i, w in enumerate(want):  # never run on a card the launcher did not pick
        got = str(torch.cuda.get_device_properties(i).uuid)
        if w[4:] != got:
            raise RuntimeError(f"device {i} is GPU-{got}, expected {w}")
    n = torch.cuda.device_count()
    budgets = [int(b) for b in os.environ.get("ADL_MEM_BUDGET_MB", "").split(",") if b]
    assert len(budgets) in (0, 1, n), f"{len(budgets)} budgets for {n} cards"
    for i, b in enumerate(budgets):  # an over-budget run should hit OOM here, not get killed by the lab's VRAM cap
        total = torch.cuda.get_device_properties(i).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, b * 2**20 / total), i)
    placement = {"device_map": "cuda"}
    if n > 1:  # weights fill each card up to this share of its budget; the rest is left for activations
        share = float(os.environ.get("ADL_WEIGHT_SHARE", "0.65"))
        placement = {"device_map": "auto", "max_memory": {i: f"{int(b * share)}MiB" for i, b in enumerate(budgets)}}
    processor = Qwen2_5OmniProcessor.from_pretrained(model)
    thinker, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True, **placement)
    offloaded = {k: v for k, v in (getattr(thinker, "hf_device_map", None) or {}).items() if v in ("cpu", "disk")}
    if offloaded:  # weights that did not fit went to the CPU: far too slow, and not what the budgets meant
        raise RuntimeError(f"weights offloaded off the GPUs, raise ADL_WEIGHT_SHARE: {list(offloaded)[:5]}")
    if info["missing_keys"]:  # a missing key means randomly initialised weights
        raise RuntimeError(f"Thinker weights missing from checkpoint: {info['missing_keys'][:5]}")
    return thinker.eval(), processor


def video_frames(path, fps=VIDEO_FPS):
    """Decode with PyAV and keep frames at `fps`. torchvision reads 0 frames from CREMA-D's VP6 .flv."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        frames = [f.to_image() for f in container.decode(stream)]
        step = float(stream.average_rate) / fps
    return [frames[int(round(t))] for t in np.arange(0, len(frames), step) if int(round(t)) < len(frames)]


def media_item(media, path):
    return ({"type": "video", "video": video_frames(path), "sample_fps": VIDEO_FPS} if media == "video"
            else {"type": media, media: path})


def encode(thinker, processor, media, path, text):
    """media is 'image', 'audio', 'video', or two of them joined by '+' (path is then a pair, given as two
    items in that order: 'video+audio' in T21, 'audio+video' in T31). Video is passed as frames, without its
    audio track."""
    items = [media_item(m, p) for m, p in zip(media.split("+"), path)] if "+" in media else [media_item(media, path)]
    conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [*items, {"type": "text", "text": text}]}]
    chat = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
    batch = processor(text=chat, audio=audios, images=images, videos=videos,
                      return_tensors="pt", padding=True, use_audio_in_video=False)
    return batch.to(thinker.device).to(thinker.dtype)


@torch.inference_mode()
def generate(thinker, processor, batch, max_new_tokens=20):
    """Greedy decode. Returns (text, new token ids, first-step logits)."""
    tok = processor.tokenizer
    # The checkpoint's generation config sets no end token, so name <|im_end|> here or decoding never stops.
    out = thinker.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                           eos_token_id=[tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id],
                           pad_token_id=tok.pad_token_id or tok.eos_token_id,
                           use_audio_in_video=False, return_dict_in_generate=True, output_scores=True)
    new = out.sequences[0, batch["input_ids"].shape[1]:]
    text = processor.batch_decode(new[None], skip_special_tokens=True)[0]
    return text, new, out.scores[0][0].float()
