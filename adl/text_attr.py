"""T25: mean post-stimulus attribution for 300 MELD train items."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from . import omni
from .answer import AnswerScore
from .attribute import GateGrads
from .emotion_probe import MELD, encode, option_order, prompt


def localizer():
    def rows(path):
        with open(path, encoding="utf8") as f:
            return list(csv.DictReader(f))

    test = {r["Utterance"].strip().casefold() for r in rows("test.csv")}
    labels = {v: k for k, v in MELD.choices.items()}
    labels["joy"] = "HAP"
    rng = random.Random(25)
    items = [(f"train/{r['Dialogue_ID']}/{r['Utterance_ID']}", r["Utterance"].strip(), labels[r["Emotion"]])
             for r in rows("train.csv") if r["Emotion"] != "surprise"
             and r["Utterance"].strip().casefold() not in test]
    return [i for k in MELD.choices for i in rng.sample([i for i in items if i[-1] == k], 50)]


def main():
    items = localizer()
    thinker, processor = omni.load()
    thinker.requires_grad_(False)
    score = AnswerScore(processor.tokenizer, 6, thinker.device)
    hooks = GateGrads(thinker)
    total = torch.zeros((omni.N_LAYERS, omni.N_GATE), device=thinker.device)
    for i, (key, line, label) in enumerate(items):
        order = option_order(MELD, key, MELD.choices)
        question = prompt(MELD, {}, MELD.choices, order)
        batch, (_, hi) = encode(thinker, processor, MELD, "A: " + line, question)
        m = score(thinker, batch, order.index(label) + 1)
        m.backward()
        for layer, gate in enumerate(hooks.acts):
            total[layer] += (gate.detach()[0, hi:].float() * gate.grad[0, hi:].float()).sum(0)
        hooks.acts = [None] * omni.N_LAYERS
        if i % 50 == 0:
            print(i+1, key, m.item(), flush=True)
    hooks.remove()
    assert torch.isfinite(total).all() and total.std() > 0
    Path("train_ids.json").write_text(json.dumps([key for key, _, _ in items]))
    np.save("text_post.npy", (total / len(items)).cpu().numpy())


if __name__ == "__main__":
    omni.run_main(main)
