"""T30: build the conflict-clip manifests from the CREMA-D manifest.

A conflict item pairs the silent video of one clip with the audio of another clip of the same actor and the
same sentence, spoken with a different emotion. No file is written or cut: the model already receives the
video frames and the audio track as two separate inputs (adl.omni.encode), so an item is a pair of paths.

Items: test actors only. For each ordered pair (emotion of the face, emotion of the voice) of two different
emotions, PER_PAIR items, each from a different actor; the sentence and, where a sentence has several
intensity levels, the level are drawn with a fixed seed. 30 ordered pairs x 20 = 600 items.
    python -m adl.conflict
writes data/manifests/cremad_conflict.jsonl (all 600), cremad_conflict5.jsonl (the 400 items in which
neither emotion is neutral) and cremad_conflict.stats.json.
A row has the fields of a CREMA-D row; labels.face_emotion and labels.voice_emotion name the two emotions,
and video_id / audio_id the two source clips.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .root import data_root
from .tasks import EMOTIONS

PER_PAIR = 20
SEED = "t30-conflict"


def build(rows):
    clips = defaultdict(list)   # (actor, sentence, emotion) -> clips, one per intensity level
    for r in rows:
        if r["split"] == "test":
            clips[r["actor"], r["labels"]["sentence"], r["labels"]["emotion"]].append(r)
    actors = sorted({a for a, _, _ in clips})
    sentences = sorted({s for _, s, _ in clips})
    out = []
    for x in sorted(EMOTIONS):          # emotion of the face
        for y in sorted(EMOTIONS):      # emotion of the voice
            if x == y:
                continue
            rng = random.Random(f"{SEED}|{x}|{y}")
            order = rng.sample(actors, len(actors))
            picked = 0
            for actor in order:
                ok = [s for s in sentences if clips.get((actor, s, x)) and clips.get((actor, s, y))]
                if not ok or picked == PER_PAIR:
                    continue
                s = rng.choice(ok)
                v = rng.choice(sorted(clips[actor, s, x], key=lambda r: r["id"]))
                a = rng.choice(sorted(clips[actor, s, y], key=lambda r: r["id"]))
                assert v["actor"] == a["actor"] and v["labels"]["sentence"] == a["labels"]["sentence"]
                assert v["labels"]["emotion"] == x and a["labels"]["emotion"] == y
                out.append({"id": f"cremad/{actor}_{s}_v{x}_a{y}", "split": "test", "actor": actor,
                            "video": v["video"], "audio": a["audio"],
                            "video_sec": v["video_sec"], "audio_sec": a["audio_sec"],
                            "video_id": v["id"], "audio_id": a["id"],
                            "labels": {"face_emotion": x, "voice_emotion": y, "sentence": s,
                                       "sex": v["labels"]["sex"], "age_group": v["labels"]["age_group"],
                                       "face_level": v["labels"]["level"], "voice_level": a["labels"]["level"]}})
                picked += 1
            assert picked == PER_PAIR, f"{x}/{y}: only {picked} actors have both clips"
    assert len({r["id"] for r in out}) == len(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="data root (default: $ADL_ROOT)")
    a = ap.parse_args()
    man = Path(a.root or data_root()) / "data/manifests"
    rows = [json.loads(line) for line in open(man / "cremad.jsonl")]
    out = build(rows)
    five = [r for r in out if "NEU" not in (r["labels"]["face_emotion"], r["labels"]["voice_emotion"])]
    for name, rs in (("cremad_conflict", out), ("cremad_conflict5", five)):
        (man / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    stats = {"items": len(out), "items_without_neutral": len(five), "per_pair": PER_PAIR,
             "actors": len({r["actor"] for r in out}),
             "items_per_actor": dict(sorted(Counter(r["actor"] for r in out).items())),
             "items_per_sentence": dict(sorted(Counter(r["labels"]["sentence"] for r in out).items())),
             "face_emotion": dict(sorted(Counter(r["labels"]["face_emotion"] for r in out).items())),
             "voice_emotion": dict(sorted(Counter(r["labels"]["voice_emotion"] for r in out).items()))}
    (man / "cremad_conflict.stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
