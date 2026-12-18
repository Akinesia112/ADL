"""Demos for the results web page: pictures of the inputs, and free descriptions with and without a mask.

    python -m adl.demo media --items ID:KIND ... --out DIR       (CPU) one JPEG per item
    python -m adl.demo describe --spec SPEC.json --out OUT.json  (GPU)
    python -m adl.demo clips --items ID:KIND ... --out DIR       (CPU) playable files for the local page:
        the silent video as H.264 MP4 (what the model saw), the audio as the original WAV
KIND is face (4 of the frames the model sees, 2 per second), voice (log spectrogram up to 8 kHz),
av (both, stacked) or image. SPEC is a list of {"id", "media": "video"|"audio", "prompt", "masks": {name: path}};
every item is also run with no mask. Masks are zeroed only on the media tokens, as in the T16-T21 tests.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from .root import data_root

DATA = data_root() / "data"
W = 800  # picture width


def rows_by_id():
    out = {}
    for p in (DATA / "manifests").glob("*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            out[r["id"]] = r
    return out


def face_strip(path, n=4, h=150):
    from .omni import video_frames
    frames = video_frames(path)
    pick = [frames[round(i * (len(frames) - 1) / (n - 1))] for i in range(n)]
    w = W // n
    strip = Image.new("RGB", (W, h))
    for i, f in enumerate(pick):
        strip.paste(f.convert("RGB").resize((w, h)), (i * w, 0))
    return strip


def spectrogram(path, h=120):
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1)
    n_fft, hop = int(sr * 0.032), int(sr * 0.008)
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * win
    db = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-6)
    db = db[:, : int(8000 / sr * n_fft)]  # up to 8 kHz
    lo, hi = np.percentile(db, [30, 99.5])
    v = np.clip((db - lo) / (hi - lo), 0, 1).T[::-1]  # low frequencies at the bottom
    stops = np.array([[11, 20, 51], [59, 79, 216], [79, 193, 198], [247, 228, 99]], float)  # the page's colours
    t = v * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    rgb = stops[i] + (stops[i + 1] - stops[i]) * (t - i)[..., None]
    return Image.fromarray(rgb.astype(np.uint8)).resize((W, h))


def picture(row, kind):
    if kind == "face":
        return face_strip(row["video"])
    if kind == "voice":
        return spectrogram(row["audio"])
    if kind == "av":
        top, bottom = face_strip(row["video"]), spectrogram(row["audio"])
        out = Image.new("RGB", (W, top.height + bottom.height))
        out.paste(top, (0, 0))
        out.paste(bottom, (0, top.height))
        return out
    img = Image.open(row["image"]).convert("RGB")
    img.thumbnail((480, 360))
    return img


def media_main(a):
    rows = rows_by_id()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in a.items:
        rid, kind = item.rsplit(":", 1)
        name = rid.split("/", 1)[1].replace("/", "_").rsplit(".", 1)[0] + f"_{kind}.jpg"
        picture(rows[rid], kind).save(out / name, quality=85)
        print(name)


def silent_h264(src, dst):
    import av
    with av.open(src) as inp, av.open(str(dst), "w") as out:
        s = inp.streams.video[0]
        o = out.add_stream("libx264", rate=s.average_rate, options={"crf": "23"})
        o.width, o.height, o.pix_fmt = s.codec_context.width // 2 * 2, s.codec_context.height // 2 * 2, "yuv420p"
        for frame in inp.decode(s):
            for pkt in o.encode(frame.reformat(o.width, o.height, "yuv420p")):
                out.mux(pkt)
        for pkt in o.encode():
            out.mux(pkt)


def clips_main(a):
    import shutil
    rows = rows_by_id()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in a.items:
        rid, kind = item.rsplit(":", 1)
        stem = rid.split("/", 1)[1].replace("/", "_").rsplit(".", 1)[0]
        if kind in ("face", "av"):
            silent_h264(rows[rid]["video"], out / f"{stem}.mp4")
            print(f"{stem}.mp4")
        if kind in ("voice", "av"):
            shutil.copy(rows[rid]["audio"], out / f"{stem}.wav")
            print(f"{stem}.wav")


def describe_main(a):
    import torch
    from . import omni
    from .lesion import GateHooks
    rows = rows_by_id()
    spec = json.loads(Path(a.spec).read_text())
    thinker, processor = omni.load()
    out = []
    for s in spec:
        row = rows[s["id"]]
        for name, mask in [("intact", None), *s["masks"].items()]:
            batch = omni.encode(thinker, processor, s["media"], row[s["media"]], s["prompt"])
            if mask is None:
                text = omni.generate(thinker, processor, batch, a.max_new_tokens)[0]
            else:
                with GateHooks(thinker, np.load(mask), "media") as hooks:
                    hooks.locate(batch["input_ids"])
                    text = omni.generate(thinker, processor, batch, a.max_new_tokens)[0]
            out.append({"id": s["id"], "prompt": s["prompt"], "condition": name, "text": text.strip()})
            print(json.dumps(out[-1]), flush=True)
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("media")
    m.add_argument("--items", nargs="+", required=True)
    m.add_argument("--out", required=True)
    c = sub.add_parser("clips")
    c.add_argument("--items", nargs="+", required=True)
    c.add_argument("--out", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--spec", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--max-new-tokens", type=int, default=60)
    a = ap.parse_args()
    {"media": media_main, "clips": clips_main, "describe": describe_main}[a.cmd](a)


if __name__ == "__main__":
    main()
