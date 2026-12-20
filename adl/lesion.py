"""Forward hooks on every Thinker MLP gate_proj: zero a neuron mask, count calls.

A mask is a bool array of shape (28, 18944); True means the neuron is zeroed.
gate_proj runs before SiLU, and SiLU(0) = 0, so this equals zeroing after the activation.

`where` picks the token positions the mask is zeroed at (T14):
    all     every position, including generated tokens (T1-T13)
    media   only the media spans (video, audio or image tokens) of the prompt; one span per media item,
            two for an audio-visual task (T21)
    video   only the image or video spans; audio spans stay intact (T29: the video+audio task with B
            zeroed on the face side only)
    post    every position after the last media span: question, options, answer header, generated tokens
For media, video and post, call locate(input_ids) before each item. A forward of more than one token must
start at position 0 (the prompt, or the prompt plus one teacher-forced token); a one-token forward
is a decoding step, which comes after the media.
"""
import numpy as np
import torch

from .omni import N_GATE, N_LAYERS

WHERE = ("all", "media", "video", "post")


def empty_mask():
    return np.zeros((N_LAYERS, N_GATE), dtype=bool)


def media_spans(thinker, input_ids):
    """[lo, hi) of each contiguous run of media tokens in a one-item batch. Assumes audio and visual
    tokens never touch; locate() checks each span holds one kind."""
    cfg = thinker.config
    ids = torch.tensor([cfg.audio_token_index, cfg.image_token_index, cfg.video_token_index],
                       device=input_ids.device)
    pos = torch.isin(input_ids[0], ids).nonzero().flatten().tolist()
    starts = [p for i, p in enumerate(pos) if i == 0 or pos[i - 1] != p - 1]
    ends = [p + 1 for i, p in enumerate(pos) if i == len(pos) - 1 or pos[i + 1] != p + 1]
    return list(zip(starts, ends))


class GateHooks:
    def __init__(self, thinker, mask=None, where="all"):
        assert where in WHERE
        self.thinker = thinker
        self.layers = thinker.model.layers
        assert len(self.layers) == N_LAYERS
        mask = empty_mask() if mask is None else mask
        self.index = [torch.from_numpy(np.flatnonzero(m)).to(thinker.device) for m in mask]
        self.where = where
        self.spans = self.visual = self.n_prompt = None
        self.calls = [0] * N_LAYERS
        self.handles = []

    def locate(self, input_ids, n_items=1):
        """n_items: media items in the prompt; each must be one contiguous run of media tokens."""
        self.n_prompt = input_ids.shape[1]
        self.spans = media_spans(self.thinker, input_ids)
        assert len(self.spans) == n_items, f"{len(self.spans)} media spans, expected {n_items}"
        cfg = self.thinker.config
        visual = torch.tensor([cfg.image_token_index, cfg.video_token_index], device=input_ids.device)
        kinds = [torch.isin(input_ids[0, lo:hi], visual) for lo, hi in self.spans]
        assert all(k.all() or not k.any() for k in kinds), "a media span mixes audio and visual tokens"
        self.visual = [bool(k[0]) for k in kinds]

    def _positions(self, n):
        """Slices of the positions to zero in a forward of n tokens; none means no zeroing."""
        if self.where == "all":
            return [slice(None)]
        if n == 1:  # decoding step
            return [slice(None)] if self.where == "post" else []
        assert n in (self.n_prompt, self.n_prompt + 1), f"forward of {n} tokens, prompt has {self.n_prompt}"
        if self.where == "media":
            return [slice(lo, hi) for lo, hi in self.spans]
        if self.where == "video":
            return [slice(lo, hi) for (lo, hi), v in zip(self.spans, self.visual) if v]
        return [slice(self.spans[-1][1], None)]

    def _hook(self, layer):
        def hook(_module, _inputs, out):
            self.calls[layer] += 1
            for pos in self._positions(out.shape[1]):
                out[:, pos, self.index[layer]] = 0
            return out
        return hook

    def __enter__(self):
        self.handles = [l.mlp.gate_proj.register_forward_hook(self._hook(i)) for i, l in enumerate(self.layers)]
        return self

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()
        self.handles = []
