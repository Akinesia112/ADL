"""Forward hooks on every Thinker MLP gate_proj: zero a neuron mask, count calls.

A mask is a bool array of shape (28, 18944); True means the neuron is zeroed.
gate_proj runs before SiLU, and SiLU(0) = 0, so this equals zeroing after the activation.
"""
import numpy as np
import torch

from .omni import N_GATE, N_LAYERS


def empty_mask():
    return np.zeros((N_LAYERS, N_GATE), dtype=bool)


class GateHooks:
    def __init__(self, thinker, mask=None):
        self.layers = thinker.model.layers
        assert len(self.layers) == N_LAYERS
        mask = empty_mask() if mask is None else mask
        self.index = [torch.from_numpy(np.flatnonzero(m)).to(thinker.device) for m in mask]
        self.calls = [0] * N_LAYERS
        self.handles = []

    def _hook(self, layer):
        def hook(_module, _inputs, out):
            self.calls[layer] += 1
            out[..., self.index[layer]] = 0
            return out
        return hook

    def __enter__(self):
        self.handles = [l.mlp.gate_proj.register_forward_hook(self._hook(i)) for i, l in enumerate(self.layers)]
        return self

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()
        self.handles = []
