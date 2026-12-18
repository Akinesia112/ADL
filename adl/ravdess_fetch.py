"""T20: fetch only the RAVDESS takes T20 uses, by HTTP range, from the per-actor video zips on Zenodo.

Each Video_Speech_Actor_XX.zip (~520 MB) holds the audio-video (01) and video-only (02) takes of all eight
emotions. T20 needs the video-only takes of six emotions, 44 of 120 per actor. One request reads a zip's
central directory and one more reads each take. Takes are checked against the zip's CRC and written
atomically, so a rerun fetches only what is missing.
    python -m adl.ravdess_fetch --root /tmp2/rayhuang/adl/data/ravdess
"""
import argparse
import http.client
import io
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .manifest import RAV_EMOTIONS

URL = "https://zenodo.org/api/records/1188976/files/Video_Speech_Actor_{:02d}.zip/content"
UA = "Mozilla/5.0 (X11; Linux x86_64)"  # Zenodo answers 403 to curl's and urllib's default agents
TAIL = 1 << 18  # bytes read from a zip's end; its central directory is about 12 KB
SLACK = 4096  # bytes read past a take's data, room for its local header's extra field
TAKES_PER_ACTOR = 44  # neutral 2 statements x 2 repetitions, five emotions x 2 intensities x 2 x 2


def get(url, first, last=None):
    """Bytes first..last (inclusive) of url, or its last -first bytes when first < 0. Returns (bytes, size)."""
    rng = f"bytes={first}" if first < 0 else f"bytes={first}-{last}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": rng})
            with urllib.request.urlopen(req, timeout=300) as r:
                if r.status != 206:
                    raise RuntimeError(f"{url}: HTTP {r.status}, not a range answer")
                return r.read(), int(r.headers["Content-Range"].rsplit("/", 1)[1])
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
            pass
        time.sleep(10 * 2 ** attempt)
    raise RuntimeError(f"{url}: {rng} failed 6 times")


class Tail(io.RawIOBase):
    """The end of a remote file: enough for zipfile to read the central directory."""

    def __init__(self, data, size):
        self.data, self.start, self.size, self.pos = data, size - len(data), size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if self.pos < self.start:
            raise OSError(f"read at {self.pos}, before the fetched tail at {self.start}")
        i = self.pos - self.start
        out = self.data[i:] if n is None or n < 0 else self.data[i:i + n]
        self.pos += len(out)
        return out


def wanted(info):
    """Video-only speech takes of the six emotions T20 uses."""
    if not info.filename.endswith(".mp4"):
        return False
    modality, channel, emotion = Path(info.filename).stem.split("-")[:3]
    return modality == "02" and channel == "01" and emotion in RAV_EMOTIONS


def takes(actor, get=get):
    url = URL.format(actor)
    data, size = get(url, -TAIL)
    found = [i for i in zipfile.ZipFile(Tail(data, size)).infolist() if wanted(i)]
    assert len(found) == TAKES_PER_ACTOR, (actor, len(found))
    return [(url, i) for i in found]


def fetch_take(url, info, dst, get=get):
    """Write one take to dst after checking its size and CRC. Returns the compressed bytes read."""
    if dst.exists():
        return 0
    name_len = len(info.filename.encode())
    blob, _ = get(url, info.header_offset, info.header_offset + 30 + name_len + info.compress_size + SLACK - 1)
    sig, *_, n_len, x_len = struct.unpack("<4s5H3L2H", blob[:30])
    assert sig == b"PK\x03\x04", (info.filename, sig)
    start = 30 + n_len + x_len
    data = blob[start:start + info.compress_size]
    assert len(data) == info.compress_size, (info.filename, len(data), info.compress_size)
    raw = data if info.compress_type == zipfile.ZIP_STORED else zlib.decompress(data, -15)
    assert len(raw) == info.file_size and zlib.crc32(raw) == info.CRC, info.filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(raw)
    tmp.rename(dst)
    return len(data)


def run(root, workers, get=get):
    with ThreadPoolExecutor(workers) as ex:
        jobs = [j for js in ex.map(lambda a: takes(a, get), range(1, 25)) for j in js]
        t0, done, nbytes = time.time(), 0, 0
        futs = [ex.submit(fetch_take, url, i, root / "video" / i.filename, get) for url, i in jobs]
        for f in as_completed(futs):
            nbytes += f.result()
            done += 1
            if done % 100 == 0 or done == len(futs):
                dt = time.time() - t0
                print(f"takes {done}/{len(futs)}  {nbytes / 2**20:.0f} MiB  {nbytes / 2**20 / dt:.2f} MiB/s", flush=True)
    return len(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    print(f"RAV_FETCH_OK {run(Path(a.root), a.workers)} takes")


if __name__ == "__main__":
    main()
