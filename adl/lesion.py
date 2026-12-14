"""Forward hooks on every Thinker MLP gate_proj: zero a neuron mask, count calls.

A mask is a bool array of shape (28, 18944); True means the neuron is zeroed.
gate_proj runs before SiLU, and SiLU(0) = 0, so this equals zeroing after the activation.

`where` picks the token positions the mask is zeroed at (T14):
    all     every position, including generated tokens (T1-T13)
    media   only the media span (video, audio or image tokens) of the prompt
    post    every position after the media span: question, options, answer header, generated tokens
For media and post, call locate(input_ids) before each item. A forward of more than one token must
start at position 0 (the prompt, or the prompt plus one teacher-forced token); a one-token forward
is a decoding step, which comes after the media.
"""
import numpy as np
import torch

from .omni import N_GATE, N_LAYERS

WHERE = ("all", "media", "post")


def empty_mask():
    return np.zeros((N_LAYERS, N_GATE), dtype=bool)


def media_span(thinker, input_ids):
    """[lo, hi) of the media tokens in a one-item batch; they are contiguous in every task here."""
    cfg = thinker.config
    ids = torch.tensor([cfg.audio_token_index, cfg.image_token_index, cfg.video_token_index],
                       device=input_ids.device)
    pos = torch.isin(input_ids[0], ids).nonzero().flatten()
    lo, hi = int(pos.min()), int(pos.max()) + 1
    assert hi - lo == len(pos), "media tokens are not contiguous"
    return lo, hi


class GateHooks:
    def __init__(self, thinker, mask=None, where="all"):
        assert where in WHERE
        self.thinker = thinker
        self.layers = thinker.model.layers
        assert len(self.layers) == N_LAYERS
        mask = empty_mask() if mask is None else mask
        self.index = [torch.from_numpy(np.flatnonzero(m)).to(thinker.device) for m in mask]
        self.where = where
        self.span = self.n_prompt = None
        self.calls = [0] * N_LAYERS
        self.handles = []

    def locate(self, input_ids):
        self.n_prompt = input_ids.shape[1]
        self.span = media_span(self.thinker, input_ids)

    def _positions(self, n):
        """Slice of the positions to zero in a forward of n tokens, or None for none."""
        if self.where == "all":
            return slice(None)
        if n == 1:  # decoding step
            return slice(None) if self.where == "post" else None
        assert n in (self.n_prompt, self.n_prompt + 1), f"forward of {n} tokens, prompt has {self.n_prompt}"
        lo, hi = self.span
        return slice(lo, hi) if self.where == "media" else slice(hi, None)

    def _hook(self, layer):
        def hook(_module, _inputs, out):
            self.calls[layer] += 1
            pos = self._positions(out.shape[1])
            if pos is not None:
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
