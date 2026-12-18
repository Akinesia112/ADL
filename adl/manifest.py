"""T2: build JSONL manifests with fixed splits.

CREMA-D is split by actor, within each sex, 50/25/25 into loc/val/test.
Places365 uses 20 pilot classes drawn with a fixed seed. Each class's 100 val images split 50/25/25.
RAVDESS (T20) is a confirmation set of 24 new actors: every row is "test".
    python -m adl.manifest [--only ravdess]
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import av
import soundfile as sf

from .root import data_root

MAX_AV_GAP_SEC = 1.0
# RAVDESS emotion codes for the six CREMA-D emotions; calm (02) and surprised (08) have no CREMA-D option.
RAV_EMOTIONS = {"01": "NEU", "03": "HAP", "04": "SAD", "05": "ANG", "06": "FEA", "07": "DIS"}
RAV_STATEMENTS = {"01": "KTD", "02": "DSD"}


def assign(items, seed):
    items = sorted(items)
    random.Random(seed).shuffle(items)
    a = round(len(items) * 0.5)
    b = a + round(len(items) * 0.25)
    return {x: "loc" if i < a else "val" if i < b else "test" for i, x in enumerate(items)}


def age_group(age):
    """Bins chosen so the 91 actors split 34 / 32 / 25."""
    return "20-29" if age < 30 else "30-44" if age < 45 else "45+"


def cremad(root):
    demo = {r["ActorID"]: r for r in csv.DictReader(open(root / "VideoDemographics.csv"))}
    table = list(csv.DictReader(open(root / "summaryTable.csv")))
    name_key = next(k for k in table[0] if "FileName" in k)
    votes = {r[name_key]: r for r in table}
    split = {}
    for sex in ("Male", "Female"):
        split.update(assign([a for a, r in demo.items() if r["Sex"] == sex], f"cremad-{sex}"))
    rows, missing, mismatch = [], [], []
    for name in (root / "clips.txt").read_text().split():
        actor, sentence, emotion, level = name.split("_")
        wav, flv = root / "AudioWAV" / f"{name}.wav", root / "VideoFlash" / f"{name}.flv"
        if not (wav.stat().st_size if wav.exists() else 0) or not (flv.stat().st_size if flv.exists() else 0):
            missing.append(name)
            continue
        with av.open(str(flv)) as c:
            video_sec = c.duration / 1e6
        audio_sec = sf.info(str(wav)).duration
        # 58 clips have a video that runs past the utterance (up to 61.8 s against 4.1 s of audio).
        # Drop them from every task so the face and voice tasks see the same clips.
        if abs(video_sec - audio_sec) > MAX_AV_GAP_SEC:
            mismatch.append([name, round(video_sec, 2), round(audio_sec, 2)])
            continue
        v = votes.get(name, {})
        rows.append({"id": f"cremad/{name}", "split": split[actor], "actor": actor,
                     "audio": str(wav), "video": str(flv),
                     "audio_sec": round(audio_sec, 3), "video_sec": round(video_sec, 3),
                     "labels": {"emotion": emotion, "sex": demo[actor]["Sex"], "sentence": sentence,
                                "level": level, "age": int(demo[actor]["Age"]),
                                "age_group": age_group(int(demo[actor]["Age"])),
                                "face_vote": v.get("FaceVote"), "voice_vote": v.get("VoiceVote")}})
    actors_per_split = defaultdict(set)
    for r in rows:
        actors_per_split[r["split"]].add(r["actor"])
    seen = Counter(a for s in actors_per_split.values() for a in s)
    assert max(seen.values()) == 1, "an actor appears in more than one split"
    return rows, {"missing_files": missing, "av_duration_mismatch": mismatch,
                  "actors": {s: len(a) for s, a in actors_per_split.items()},
                  "clips": dict(Counter(r["split"] for r in rows)),
                  "emotion_by_split": {f"{s}/{e}": n for (s, e), n in
                                       sorted(Counter((r["split"], r["labels"]["emotion"]) for r in rows).items())},
                  "sex_by_split": {f"{s}/{x}": n for (s, x), n in
                                   sorted(Counter((r["split"], r["labels"]["sex"]) for r in rows).items())}}


def places(root, n_classes=20, seed=0):
    cats = [line.split()[0] for line in open(root / "categories_places365.txt")]
    pilot = set(random.Random(seed).sample(cats, n_classes))
    by_class = defaultdict(list)
    for line in open(root / "places365_val.txt"):
        f, c = line.split()
        if cats[int(c)] in pilot:
            by_class[cats[int(c)]].append(f)
    rows = []
    for c, files in sorted(by_class.items()):
        sp = assign(files, f"places-{c}")
        rows += [{"id": f"places/{f}", "split": sp[f], "actor": None,
                  "image": str(root / "val_256" / f), "labels": {"scene": c}} for f in sorted(files)]
    assert all(Path(r["image"]).exists() for r in rows)
    return rows, {"classes": sorted(pilot), "images": dict(Counter(r["split"] for r in rows))}


# Man-made, object-centred Caltech-101 classes with at least 60 images. Chosen by hand: a random
# draw gave joshua_tree (a desert landscape), animals and plants, which would blur scene vs object.
OBJECT_CLASSES = ["airplanes", "buddha", "car_side", "chair", "chandelier", "electric_guitar", "euphonium",
                  "ewer", "grand_piano", "helicopter", "lamp", "laptop", "menorah", "Motorbikes", "revolver",
                  "soccer_ball", "stop_sign", "umbrella", "watch", "yin_yang"]


def caltech(root, per_class=80):
    """Single-object photos for the A localizer control and the object off-target task.
    Each class keeps at most 80 images, split 50/25/25."""
    rows = []
    for c in OBJECT_CLASSES:
        assert len(list((root / "101_ObjectCategories" / c).iterdir())) >= 60, c
        files = sorted(p.name for p in (root / "101_ObjectCategories" / c).iterdir())
        files = sorted(random.Random(f"objects-{c}").sample(files, min(per_class, len(files))))
        sp = assign(files, f"objects-{c}")
        rows += [{"id": f"objects/{c}/{f}", "split": sp[f], "actor": None,
                  "image": str(root / "101_ObjectCategories" / c / f), "labels": {"object": c}} for f in files]
    return rows, {"classes": sorted({r["labels"]["object"] for r in rows}),
                  "images": dict(Counter(r["split"] for r in rows))}


def ravdess(root):
    """RAVDESS speech takes of the six emotions: the audio-only file for voice tasks and the video-only
    file, cropped by adl.ravdess_prep, for face tasks. Odd actor numbers are male."""
    rows, missing = [], []
    for wav in sorted((root / "audio").glob("Actor_*/03-01-*.wav")):
        _, _, emo, level, stmt, rep, actor = wav.stem.split("-")
        if emo not in RAV_EMOTIONS:
            continue
        face = root / "face" / f"02-01-{emo}-{level}-{stmt}-{rep}-{actor}.mp4"
        if not face.exists():
            missing.append(face.name)
            continue
        rows.append({"id": f"ravdess/{emo}-{level}-{stmt}-{rep}-{actor}", "split": "test", "actor": f"rav{actor}",
                     "audio": str(wav), "video": str(face),
                     "labels": {"emotion": RAV_EMOTIONS[emo], "sex": "Male" if int(actor) % 2 else "Female",
                                "sentence": RAV_STATEMENTS[stmt],
                                "intensity": "none" if emo == "01" else {"01": "normal", "02": "strong"}[level]}})
    return rows, {"missing_faces": missing, "actors": len({r["actor"] for r in rows}), "clips": len(rows),
                  "emotion": dict(Counter(r["labels"]["emotion"] for r in rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="default: $ADL_ROOT/data")
    ap.add_argument("--only", nargs="+", help="build only these manifests (others are left as they are)")
    a = ap.parse_args()
    data = Path(a.data) if a.data else data_root() / "data"
    out = data / "manifests"
    out.mkdir(exist_ok=True)
    builders = {"cremad": lambda: cremad(data / "cremad"), "places": lambda: places(data / "places365"),
                "objects": lambda: caltech(data / "caltech101"), "ravdess": lambda: ravdess(data / "ravdess")}
    names = a.only or ["cremad", "places", "objects"]
    stats_path = out / "stats.json"
    stats = json.loads(stats_path.read_text()) if a.only and stats_path.exists() else {}
    for name in names:
        rows, info = builders[name]()
        tmp = out / f"{name}.jsonl.part"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.rename(out / f"{name}.jsonl")
        stats[name] = info
    stats_path.write_text(json.dumps(stats, indent=1))
    print(json.dumps({n: stats[n] for n in names}, indent=1))


if __name__ == "__main__":
    main()
