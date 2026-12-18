"""T20: RAVDESS video-only takes -> 480x360, center-cropped to 4:3, the size of CREMA-D's clips.

RAVDESS is 1280x720; the crop keeps the actor's head and shoulders and drops the white margins.
    python -m adl.ravdess_prep --root /tmp2/rayhuang/adl/data/ravdess
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av

from .manifest import RAV_EMOTIONS

W, H = 480, 360


def prep(src, dst):
    if dst.exists() and dst.stat().st_size:
        return
    tmp = dst.with_name(dst.stem + ".part.mp4")
    with av.open(str(src)) as inp, av.open(str(tmp), "w") as out:
        s = inp.streams.video[0]
        o = out.add_stream("mpeg4", rate=s.average_rate)
        o.width, o.height, o.pix_fmt, o.bit_rate = W, H, "yuv420p", 2_000_000
        for frame in inp.decode(s):
            img = frame.to_image()
            w, h = img.size
            left = (w - h * 4 // 3) // 2
            img = img.crop((left, 0, left + h * 4 // 3, h)).resize((W, H))
            for p in o.encode(av.VideoFrame.from_image(img)):
                out.mux(p)
        for p in o.encode():
            out.mux(p)
    tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = Path(a.root)
    (root / "face").mkdir(exist_ok=True)
    srcs = [p for p in sorted((root / "video").glob("Actor_*/02-01-*.mp4")) if p.stem.split("-")[2] in RAV_EMOTIONS]
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(prep, srcs, [root / "face" / p.name for p in srcs]))
    print(f"faces {len(list((root / 'face').glob('02-01-*.mp4')))} of {len(srcs)}")


if __name__ == "__main__":
    main()
