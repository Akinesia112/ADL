"""T23/T24 paired first-token scores. Each forward shares one stimulus across mask conditions."""
import argparse
import csv
import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import omni
from .evaluate import load_rows, manifest_rows
from .lesion import GateHooks, media_spans
from .tasks import EMOTIONS, TASKS, Task, option_order, prompt

MELD = Task("meld", "text", "emotion", "Which emotion is speaker A expressing?", EMOTIONS)
TREC = Task("trec", "text", "type", "What type of answer does this question ask for?",
            {"ABBR": "abbreviation", "DESC": "description or explanation", "ENTY": "entity or thing",
             "HUM": "person or group", "LOC": "location", "NUM": "number or date"})
ZH = Task("zh", "text", "emotion", "A 的情緒如何？", dict(zip(EMOTIONS, "生氣 厭惡 害怕 開心 中性 難過".split())))
DEMOS = ["你在幹什麼！！", "你在幹什麼？", "你又把我重要的檔案刪了！你在幹什麼！！", "今天下午三點開會。"]
SIZES = dict(face_emotion=50, voice_emotion=50, voice_sentence=25, face_sex=75, voice_sex=75,
             face_age=50, voice_age=50, scene=20, object=15)


def stimuli(root):
    yield ZH, [(f"zh/{i}", None, f"A：{line}", None) for i, line in enumerate(DEMOS)]
    labels = {v: k for k, v in EMOTIONS.items()}
    labels["joy"] = "HAP"
    with open("test.csv", encoding="utf8") as f:
        items = [(f"meld/{r['Dialogue_ID']}/{r['Utterance_ID']}", r["Dialogue_ID"],
                  "A: " + r["Utterance"].strip(), labels[r["Emotion"]])
                 for r in csv.DictReader(f) if r["Emotion"] != "surprise"]
    rng = random.Random(22)
    yield MELD, [i for k in EMOTIONS for i in rng.sample([i for i in items if i[-1] == k], 50)]
    with open("trec.txt", encoding="latin1") as f:
        yield TREC, [(f"trec/{i}", None, line.split(" ", 1)[1].strip(), line.split(":")[0])
                     for i, line in enumerate(f)]
    with open("cped.csv", encoding="utf-8-sig") as f:
        labels = {v: k for k, v in EMOTIONS.items()}
        labels["happy"] = labels.pop("happiness")
        items = [(f"cped/{r['Utterance_ID']}", r["Dialogue_ID"], "A：" + r["Utterance"].strip(),
                  labels[r["Emotion"]]) for r in csv.DictReader(f) if r["Emotion"] in labels]
    rng = random.Random(23)
    yield replace(ZH, name="cped"), [i for k in EMOTIONS
                                    for i in rng.sample([i for i in items if i[-1] == k], 100)]
    copy = replace(MELD, name="copy", question="Which option exactly repeats the word above?")
    yield copy, [(f"copy/{k}/{j}", k, word, k) for k, word in EMOTIONS.items() for j in range(20)]
    for name, k in SIZES.items():
        task = TASKS[name]
        rows = manifest_rows(root, task)
        options = task.options(rows)
        if len(options) > 6:
            task = replace(task, choices={v: options[v] for v in sorted(options)[:6]})
        yield task, [(r["id"], r["actor"], task.path(r), r["labels"][task.label])
                     for r in load_rows(rows, "test", task, k)]


def masks(root, text, joint):
    base = root / "runs/masks"
    arms = {"intact": ("all", np.zeros((28, 18944), bool))}
    if text and not joint:
        for name, folder, size in (("B", "B_media_excl", 5), ("C", "C_media_excl2", 1)):
            for where in ("media", "all"):
                for s in ("", "_s0", "_s1", "_s2"):
                    stem = f"random_{size}{s}" if s else f"target_{size}"
                    arms[f"{name}_{where}{s}"] = where, np.load(base / folder / f"{stem}.npy")
    for name in (("E",) if joint else ("D", "D1")):
        for s in ("", "_s0", "_s1", "_s2"):
            arms[name+s] = "post", np.load(f"shared/{name}{s}.npy")
    for name, (_, mask) in arms.items():
        assert mask.dtype == bool and mask.shape == (28, 18944)
        if "_s" in name:
            target = arms[name.rsplit("_s", 1)[0]][1]
            assert np.array_equal(mask.sum(1), target.sum(1)) and not np.array_equal(mask, target)
    return arms


def encode(model, processor, task, value, question):
    if task.media != "text":
        batch = omni.encode(model, processor, task.media, value, question)
        span, = media_spans(model, batch["input_ids"])
        return batch, span
    chat = processor.apply_chat_template([
        {"role": "system", "content": [{"type": "text", "text": omni.SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": value + "\n\n" + question}]}
    ], add_generation_prompt=True, tokenize=False)
    if isinstance(chat, list):
        chat, = chat
    start = chat.index(value)
    end = start + len(value)
    tokens = processor.tokenizer(chat, return_offsets_mapping=True, return_tensors="pt")
    offsets = tokens.pop("offset_mapping")[0].tolist()
    pos = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
    lo, hi = pos[0], pos[-1] + 1
    assert pos == list(range(lo, hi)) and offsets[lo][0] >= start
    assert not chat[end:offsets[hi-1][1]].strip() and hi < len(offsets)
    return tokens.to(model.device), (lo, hi)


class PairedForward:
    """The encoder runs once. Expand only the Thinker's batch, one row per intervention."""
    def __init__(self, model, arms):
        self.model = model
        self.arms = arms
        self.mask = torch.from_numpy(np.stack([m for _, m in arms.values()])).to(model.device)
        self.where = [w for w, _ in arms.values()]

    def expand(self, module, args, kw):
        n = len(self.arms)
        kw["inputs_embeds"] = kw["inputs_embeds"].expand(n, -1, -1)
        kw["position_ids"] = kw["position_ids"].expand(-1, n, -1)
        kw["attention_mask"] = kw["attention_mask"].expand(n, -1)
        return args, kw

    def gate(self, i):
        def apply(module, args, out):
            out.masked_fill_(self.active[:, :, None] & self.mask[:, i, None, :], 0)
            return out
        return apply

    def __enter__(self):
        self.handles = [self.model.model.register_forward_pre_hook(self.expand, with_kwargs=True)]
        self.handles += [l.mlp.gate_proj.register_forward_hook(self.gate(i))
                         for i, l in enumerate(self.model.model.layers)]
        return self

    def __exit__(self, *_):
        for h in self.handles:
            h.remove()

    def __call__(self, batch, span):
        lo, hi = span
        pos = np.arange(batch["input_ids"].size(1))
        ranges = {"all": pos >= 0, "media": (pos >= lo) & (pos < hi), "post": pos >= hi}
        self.active = torch.as_tensor(np.stack([ranges[w] for w in self.where]), device=self.model.device)
        return self.model(**batch, use_cache=False, use_audio_in_video=False).logits[:, -1].float()


def check(model, arms, batch, span, digits, scores):
    """Independent single-item reference using the original positional hooks."""
    for i, (name, (where, mask)) in enumerate(arms.items()):
        if "_s" in name:
            continue
        with GateHooks(model, mask, where) as hooks:
            hooks.spans, hooks.n_prompt = [span], batch["input_ids"].size(1)
            ref = model(**batch, use_cache=False, use_audio_in_video=False).logits[0, -1].float()
            assert hooks.calls == [1] * 28
        diff = float((ref[digits] - scores[i, digits]).abs().max())
        print(name, "max logit difference", diff, flush=True)
        assert diff < 1.0 and ref[digits].argmax() == scores[i, digits].argmax()


@torch.inference_mode()
def main(root, out, *tasks, joint=False):
    out.mkdir(exist_ok=True, parents=True)
    model, processor = omni.load()
    model.lm_head.register_forward_pre_hook(lambda m, args: (args[0][:, -1:],))
    checked = set()
    for task, items in stimuli(root):
        if tasks and task.name not in tasks:
            continue
        path = out / f"{task.name}.jsonl"
        done = {json.loads(line)["id"] for line in path.read_text().splitlines()} if path.exists() else set()
        arms = masks(root, task.media == "text", joint)
        paired = PairedForward(model, arms)
        digits = [processor.tokenizer.convert_tokens_to_ids(str(i+1)) for i in range(len(task.choices))]
        print(task.name, len(items), "done", len(done), flush=True)
        with path.open("a") as f:
            for j, (key, group, value, label) in enumerate(items):
                if key in done:
                    continue
                order = option_order(task, key, task.choices)
                batch, span = encode(model, processor, task, value, prompt(task, {}, task.choices, order))
                with paired:
                    scores = paired(batch, span)
                if task.media not in checked:
                    check(model, arms, batch, span, digits, scores)
                    checked.add(task.media)
                opt = scores[:, digits].cpu().numpy()
                assert np.isfinite(opt).all() and len(opt) == len(arms)
                first = scores.argmax(1).tolist()
                record = dict(id=key, group=group or key, label=label, order=order, span=span,
                              length=batch["input_ids"].size(1), logits=dict(zip(arms, opt.tolist())),
                              first={a: order[digits.index(t)] if t in digits else None
                                     for a, t in zip(arms, first)})
                print(json.dumps(record), file=f, flush=True)
                if j % 50 == 0:
                    print(task.name, j+1, "peak GB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
        assert len(path.read_text().splitlines()) == len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--joint", action="store_true", help="T25 three-way mask E only")
    args = parser.parse_args()
    omni.run_main(lambda: main(args.root, args.out, *args.tasks, joint=args.joint))
