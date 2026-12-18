"""T26: is E an emotion-judgment set, or neutral bias, emotion-word mapping, or general answering?

    python -m adl.t26 build ROOT DATA OUT/trials.jsonl     (CPU) fixed trial lists, seed 26
    python -m adl.t26 run ROOT DATA OUT [TASK ...]          (GPU) first-step option scores per arm

Task families (docs/test-plan.md, T26):
    a_*   five-way emotion choice with no neutral option          (rules out neutral bias)
    b_*   reference + two options, "which shows the same feeling"  (rules out emotion words / option labels)
    c_*   same format, non-emotion question                        (rules out general comparison / answering)
Arms: intact; E and D1 zeroed after the last stimulus (post); B and C zeroed on the stimuli (media);
E_ar, E zeroed everywhere after the reference (matching tasks only). Each target has 3 layer-matched
random masks (_s0.._s2). DATA holds dev.csv (MELD dev), cped_valid.csv, trec.txt and shared/{E,D1}*.npy.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

EMO5 = ["ANG", "DIS", "FEA", "HAP", "SAD"]
EN = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happiness", "SAD": "sadness"}
ZH = {"ANG": "生氣", "DIS": "厭惡", "FEA": "害怕", "HAP": "開心", "SAD": "難過"}
TREC5 = ["DESC", "ENTY", "HUM", "LOC", "NUM"]
N = 40  # trials per reference class; 5 classes -> 200 per task

ASK_A = {"a_face": "Watch the video of the person's face and choose the emotion the person is expressing:",
         "a_voice": "Listen to the speech clip and choose the correct emotion of the speaker:",
         "a_meld": "Which emotion is speaker A expressing?",
         "a_cped": "A 的情緒如何？"}
CLIP = " Answer with the clip number only."
ASK_M = {"b_face": "Which clip, 1 or 2, shows a person expressing the same feeling as the person in the reference?" + CLIP,
         "b_voice": "Which clip, 1 or 2, is spoken with the same feeling as the reference?" + CLIP,
         "b_meld": "Which option, 1 or 2, expresses the same feeling as the reference? Answer with the option number only.",
         "b_cped": "哪一個選項表達的感受和參考相同，1 還是 2？只回答選項編號。",
         "c_face": "Which clip, 1 or 2, shows the same person as the reference?" + CLIP,
         "c_voice": "Which clip, 1 or 2, is spoken by the same person as the reference?" + CLIP,
         "c_sentence": "Which clip, 1 or 2, says the same words as the reference?" + CLIP,
         "c_trec": "Which question, 1 or 2, asks for the same kind of answer as the reference question? "
                   "Answer with the option number only."}
MEDIA = {"face": "video", "voice": "audio", "sentence": "audio", "meld": "text", "cped": "text", "trec": "text"}


def media_of(task):
    return MEDIA[task.split("_", 1)[1]]


# ---------- trials (CPU) ----------

def ravdess(root):
    rows = [json.loads(l) for l in open(root / "data/manifests/ravdess.jsonl")]
    for r in rows:
        r["rep"] = r["id"].split("/")[1].split("-")[3]
    return rows


def meld(data):
    lab = {"anger": "ANG", "disgust": "DIS", "fear": "FEA", "joy": "HAP", "sadness": "SAD"}
    fix = str.maketrans({"\x92": "'", "\x91": "'", "\x93": '"', "\x94": '"', "\x96": "-", "\x97": "-", "\x85": "..."})
    with open(data / "dev.csv", encoding="utf8") as f:
        rows = [(f"meld_dev/{r['Dialogue_ID']}/{r['Utterance_ID']}", r["Dialogue_ID"],
                 " ".join(r["Utterance"].translate(fix).split()), lab[r["Emotion"]])
                for r in csv.DictReader(f) if r["Emotion"] in lab]
    return [r for r in rows if len(r[2].split()) >= 4]


def cped(data):
    lab = {"anger": "ANG", "disgust": "DIS", "fear": "FEA", "happy": "HAP", "sadness": "SAD"}
    with open(data / "cped_valid.csv", encoding="utf-8-sig") as f:
        rows = [(f"cped_valid/{r['Utterance_ID']}", r["Dialogue_ID"], r["Utterance"].strip(), lab[r["Emotion"]])
                for r in csv.DictReader(f) if r["Emotion"] in lab]
    return [r for r in rows if len(r[2]) >= 5]


def trec(data):
    with open(data / "trec.txt", encoding="latin1") as f:
        rows = [(f"trec/{i}", f"trec/{i}", line.split(" ", 1)[1].strip(), line.split(":")[0])
                for i, line in enumerate(f)]
    return [r for r in rows if r[3] in TREC5]


def five_way(task, rows, rng):
    """rows: (id, group, stimulus, label). Up to N per class, no neutral option."""
    out = []
    for k in EMO5:
        pool = [r for r in rows if r[3] == k]
        for rid, group, stim, label in rng.sample(pool, min(N, len(pool))):
            order = random.Random(f"{task}|{rid}").sample(EMO5, 5)
            out.append(dict(task=task, id=rid, group=group, items=[stim], label=label, order=order))
    return out


def text_match(task, rows, classes, rng, quote):
    """Reference of class X; one option of class X, one of another class; three different groups."""
    out = []
    for k in classes:
        refs = [r for r in rows if r[3] == k]
        rng.shuffle(refs)
        for i in range(N):
            ref = refs[i % len(refs)]  # reuse a reference only when the class has fewer than N
            y = rng.choice([c for c in classes if c != k])
            same = rng.choice([r for r in rows if r[3] == k and r[1] != ref[1]])
            other = rng.choice([r for r in rows if r[3] == y and r[1] not in (ref[1], same[1])])
            ans = i % 2
            opts = [same, other] if ans == 0 else [other, same]
            out.append(dict(task=task, id=f"{task}/{k}/{i}", group=ref[1], answer=ans, ref_label=k, foil_label=y,
                            items=[quote(ref[2]), quote(opts[0][2]), quote(opts[1][2])],
                            src=[ref[0], opts[0][0], opts[1][0]]))
    return out


def rav_triplets(rows, rng, kind):
    """kind 'feeling': options are one other actor, same sentence and repetition, emotions X and Y.
    kind 'person': ref actor a; options are a and a same-sex actor b, both emotion Z != ref emotion.
    kind 'sentence': options are one other actor, emotion Z != ref emotion, the two sentences."""
    strong = [r for r in rows if r["labels"]["emotion"] in EMO5 and r["labels"]["intensity"] == "strong"]
    idx = {(r["actor"], r["labels"]["emotion"], r["labels"]["sentence"], r["rep"]): r for r in strong}
    actors = sorted({r["actor"] for r in strong})
    sex = {r["actor"]: r["labels"]["sex"] for r in strong}
    out = []
    for k in EMO5:
        refs = [r for r in strong if r["labels"]["emotion"] == k]
        for i in range(N):
            ref = rng.choice(refs)
            a = ref["actor"]
            s, rep = rng.choice(["KTD", "DSD"]), rng.choice(["01", "02"])
            if kind == "feeling":
                b = rng.choice([x for x in actors if x != a])
                y = rng.choice([e for e in EMO5 if e != k])
                good, bad = idx[(b, k, s, rep)], idx[(b, y, s, rep)]
            elif kind == "person":
                z = rng.choice([e for e in EMO5 if e != k])
                b = rng.choice([x for x in actors if x != a and sex[x] == sex[a]])
                good, bad = idx[(a, z, s, rep)], idx[(b, z, s, rep)]
            else:
                z = rng.choice([e for e in EMO5 if e != k])
                b = rng.choice([x for x in actors if x != a])
                s0 = ref["labels"]["sentence"]
                good, bad = idx[(b, z, s0, rep)], idx[(b, z, "DSD" if s0 == "KTD" else "KTD", rep)]
            ans = i % 2
            out.append(dict(ref=ref, opts=[good, bad] if ans == 0 else [bad, good], answer=ans, group=a, ref_label=k))
    return out


def build(root, data, path):
    rng = random.Random(26)
    rav = ravdess(root)
    trials = []
    nonneutral = [r for r in rav if r["labels"]["emotion"] in EMO5]
    for task, m in (("a_face", "video"), ("a_voice", "audio")):
        rows = [(r["id"], r["actor"], r[m], r["labels"]["emotion"]) for r in nonneutral]
        trials += five_way(task, rows, rng)
    en, zh = meld(data), cped(data)
    trials += five_way("a_meld", [(i, g, "A: " + t, k) for i, g, t, k in en], rng)
    trials += five_way("a_cped", [(i, g, "A：" + t, k) for i, g, t, k in zh], rng)
    for kind, tasks in (("feeling", ("b_face", "b_voice")), ("person", ("c_face", "c_voice")),
                        ("sentence", ("c_sentence",))):
        for i, t in enumerate(rav_triplets(rav, rng, kind)):
            for task in tasks:
                m = media_of(task)
                trials.append(dict(task=task, id=f"{task}/{t['ref_label']}/{i}", group=t["group"], answer=t["answer"],
                                   ref_label=t["ref_label"], items=[t["ref"][m]] + [o[m] for o in t["opts"]],
                                   src=[t["ref"]["id"]] + [o["id"] for o in t["opts"]]))
    trials += text_match("b_meld", en, EMO5, rng, lambda s: f'"{s}"')
    trials += text_match("b_cped", zh, EMO5, rng, lambda s: f"「{s}」")
    trials += text_match("c_trec", trec(data), TREC5, rng, lambda s: f'"{s}"')
    with open(path, "w") as f:
        for t in trials:
            print(json.dumps(t, ensure_ascii=False), file=f)
    count = defaultdict(int)
    for t in trials:
        count[t["task"]] += 1
    print(dict(count))
    print("unique refs:", {k: len({t["src"][0] for t in trials if t["task"] == k}) for k in count if k[0] in "bc"})
    print("media files:", len({p for t in trials for p in t["items"] if p.startswith("/")}))


# ---------- scoring (GPU) ----------

def arms(root, data, matching):
    out = {"intact": ("all", np.zeros((28, 18944), bool))}
    fams = [("E", "post", lambda s: data / f"shared/E{s}.npy"),
            ("D1", "post", lambda s: data / f"shared/D1{s}.npy"),
            ("B", "media", lambda s: root / f"runs/masks/B_media_excl/{'random_5' + s if s else 'target_5'}.npy"),
            ("C", "media", lambda s: root / f"runs/masks/C_media_excl2/{'random_1' + s if s else 'target_1'}.npy")]
    if matching:
        fams.append(("E_ar", "afterref", lambda s: data / f"shared/E{s}.npy"))
    for name, where, path in fams:
        for s in ("", "_s0", "_s1", "_s2"):
            out[name + s] = where, np.load(path(s))
    for name, (_, m) in out.items():
        assert m.dtype == bool and m.shape == (28, 18944)
        if "_s" in name:
            t = out[name.rsplit("_s", 1)[0]][1]
            assert np.array_equal(m.sum(1), t.sum(1)) and not np.array_equal(m, t)
    return out


def question(t):
    if t["task"].startswith("a_"):
        words = ZH if t["task"] == "a_cped" else EN
        lines = "\n".join(f"{i}: {words[v]}" for i, v in enumerate(t["order"], 1))
        return f"{ASK_A[t['task']]}\n{lines}\nAnswer with the option index only."
    return ASK_M[t["task"]]


def encode(model, processor, t):
    """Returns the batch and the [lo, hi) token span of each stimulus, in order."""
    import torch
    from qwen_omni_utils import process_mm_info
    from . import omni
    from .lesion import media_spans
    m = media_of(t["task"])
    sys = [{"role": "system", "content": [{"type": "text", "text": omni.SYSTEM}]}]
    if m != "text":
        if len(t["items"]) == 1:
            content = [omni.media_item(m, t["items"][0]), {"type": "text", "text": question(t)}]
        else:
            content = []
            for label, p in zip(["Reference:", "Clip 1:", "Clip 2:"], t["items"]):
                content += [{"type": "text", "text": label}, omni.media_item(m, p)]
            content.append({"type": "text", "text": question(t)})
        conv = sys + [{"role": "user", "content": content}]
        chat = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
        batch = processor(text=chat, audio=audios, images=images, videos=videos, return_tensors="pt",
                          padding=True, use_audio_in_video=False).to(model.device).to(model.dtype)
        spans = media_spans(model, batch["input_ids"])
        assert len(spans) == len(t["items"]), spans
        return batch, spans
    if len(t["items"]) == 1:
        body = t["items"][0]
    else:
        zh = t["task"].endswith("cped")
        labels = ["參考：", "選項 1：", "選項 2："] if zh else ["Reference: ", "Option 1: ", "Option 2: "]
        body = "\n".join(l + s for l, s in zip(labels, t["items"]))
    conv = sys + [{"role": "user", "content": [{"type": "text", "text": body + "\n\n" + question(t)}]}]
    chat = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    if isinstance(chat, list):
        chat, = chat
    tokens = processor.tokenizer(chat, return_offsets_mapping=True, return_tensors="pt")
    offsets = tokens.pop("offset_mapping")[0].tolist()
    spans, at = [], chat.index(body)
    for s in t["items"]:
        start = chat.index(s, at)
        end = at = start + len(s)
        pos = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
        assert pos == list(range(pos[0], pos[-1] + 1))
        spans.append((pos[0], pos[-1] + 1))
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1)), spans
    return tokens.to(model.device), spans


class Paired:
    """One stimulus, many arms: the Thinker's batch is expanded to one row per arm, in chunks."""
    def __init__(self, model, arms, row_tokens=24000):
        import torch
        self.model, self.names, self.row_tokens = model, list(arms), row_tokens
        self.where = [w for w, _ in arms.values()]
        self.mask = torch.from_numpy(np.stack([m for _, m in arms.values()])).to(model.device)

    def expand(self, module, args, kw):
        n = self.n
        kw["inputs_embeds"] = kw["inputs_embeds"].expand(n, -1, -1)
        kw["position_ids"] = kw["position_ids"].expand(-1, n, -1)
        # One unpadded item: an all-ones mask. Dropping it lets SDPA use its causal kernel instead of
        # materialising rows x heads x L x L float32 scores (8.7 GB for three videos at 8 rows).
        am = kw.get("attention_mask")
        assert am is None or bool(am.all())
        kw["attention_mask"] = None
        return args, kw

    def gate(self, i):
        def apply(module, args, out):
            out.masked_fill_(self.active[:, :, None] & self.mask[self.rows, i, None, :], 0)
            return out
        return apply

    def __call__(self, batch, spans):
        import torch
        L = batch["input_ids"].size(1)
        pos = np.arange(L)
        media = np.zeros(L, bool)
        for lo, hi in spans:
            media[lo:hi] = True
        ranges = {"all": pos >= 0, "media": media, "post": pos >= spans[-1][1], "afterref": pos >= spans[0][1]}
        step = max(1, self.row_tokens // L)
        handles = [self.model.model.register_forward_pre_hook(self.expand, with_kwargs=True)]
        handles += [l.mlp.gate_proj.register_forward_hook(self.gate(i)) for i, l in enumerate(self.model.model.layers)]
        out = []
        try:
            for lo in range(0, len(self.names), step):
                self.rows = list(range(lo, min(lo + step, len(self.names))))
                self.n = len(self.rows)
                self.active = torch.as_tensor(np.stack([ranges[self.where[r]] for r in self.rows]), device=self.model.device)
                out.append(self.model(**batch, use_cache=False, use_audio_in_video=False).logits[:, -1].float())
        finally:
            for h in handles:
                h.remove()
        return torch.cat(out)


def check(model, arms, batch, spans, digits, scores):
    """Single-row reference through the original GateHooks, for the arms it can express."""
    from .lesion import GateHooks
    for i, (name, (where, mask)) in enumerate(arms.items()):
        if "_s" in name or where == "afterref":
            continue
        with GateHooks(model, mask, where) as hooks:
            hooks.spans, hooks.n_prompt = spans, batch["input_ids"].size(1)
            ref = model(**batch, use_cache=False, use_audio_in_video=False).logits[0, -1].float()
            assert hooks.calls == [1] * 28
        r, b = ref[digits], scores[i, digits]
        diff = float((r - b).abs().max())
        top = r.topk(2).values
        margin = float(top[0] - top[1])
        same = bool(r.argmax() == b.argmax())
        print(name, where, "max logit difference", round(diff, 4), "same top", same, "ref margin", round(margin, 4), flush=True)
        # bf16 batching moves logits by up to ~0.25; a flip is only allowed when the reference is a near tie
        assert diff < 1.0 and (same or margin <= 2 * diff), (r.tolist(), b.tolist())


def run(root, data, out, tasks):
    import torch
    from . import omni
    trials = [json.loads(l) for l in open(out / "trials.jsonl")]
    model, processor = omni.load()
    model.lm_head.register_forward_pre_hook(lambda m, args: (args[0][:, -1:],))
    whole = model.get_video_features
    cache = {}

    def per_video(pixel_values_videos, video_grid_thw):
        """The vision encoder attends within each frame (cu_seqlens), but its SDPA path builds one dense
        mask over all patches: 8.7 GB for three videos. Encoding video by video is the same computation.
        Cached per item, so each chunk of arms reuses it."""
        if "v" not in cache:  # cleared before every item: a freed tensor's address can be reused
            parts = pixel_values_videos.split(video_grid_thw.prod(-1).tolist())
            cache["v"] = torch.cat([whole(x, g[None]) for x, g in zip(parts, video_grid_thw)])
        return cache["v"]
    model.get_video_features = per_video
    order = list(dict.fromkeys(t["task"] for t in trials))
    with torch.inference_mode():
        for task in order:
            if tasks and task not in tasks:
                continue
            items = [t for t in trials if t["task"] == task]
            path = out / f"{task}.jsonl"
            done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
            a = arms(root, data, not task.startswith("a_"))
            paired = Paired(model, a)
            n_opt = 5 if task.startswith("a_") else 2
            digits = [processor.tokenizer.convert_tokens_to_ids(str(i + 1)) for i in range(n_opt)]
            print(task, len(items), "done", len(done), flush=True)
            checked = bool(done)
            with path.open("a") as f:
                for j, t in enumerate(items):
                    if t["id"] in done:
                        continue
                    cache.clear()
                    batch, spans = encode(model, processor, t)
                    scores = paired(batch, spans)
                    if not checked:
                        check(model, a, batch, spans, digits, scores)
                        checked = True
                    opt = scores[:, digits].cpu().numpy()
                    assert np.isfinite(opt).all() and len(opt) == len(a)
                    first = scores.argmax(1).tolist()
                    rec = dict(id=t["id"], group=t["group"], spans=spans, length=batch["input_ids"].size(1),
                               logits=dict(zip(a, opt.round(4).tolist())),
                               first={k: (digits.index(x) if x in digits else None) for k, x in zip(a, first)})
                    rec.update({k: t[k] for k in ("label", "order", "answer", "ref_label") if k in t})
                    print(json.dumps(rec), file=f, flush=True)
                    if j % 25 == 0:
                        print(task, j + 1, "len", rec["length"], "peak GB",
                              round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
            assert len(path.read_text().splitlines()) == len(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "run"])
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("tasks", nargs="*")
    a = p.parse_args()
    if a.cmd == "build":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        build(a.root, a.data, a.out)
    else:
        from . import omni
        omni.run_main(lambda: run(a.root, a.data, a.out, a.tasks))
