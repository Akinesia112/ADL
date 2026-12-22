"""Task registry: which input each task shows, what it asks, and how an answer is judged.

A manifest row is a dict:
    {"id": str, "split": "loc" | "val" | "test", "actor": str | None,
     "image" | "audio" | "video": path, "labels": {name: value}}
A task reads one media path and one label from a row.
"""
import random
import re
from dataclasses import dataclass, field, replace

EMOTIONS = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happiness", "NEU": "neutral", "SAD": "sadness"}
HBA_EMOTIONS = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
SEXES = {"Male": "male", "Female": "female"}
# Added because face_sex sat at 100% on val: a harder speaker-trait task with headroom to drop.
AGE_GROUPS = {"20-29": "20 to 29 years old", "30-44": "30 to 44 years old", "45+": "45 years old or older"}
SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
RAV_SENTENCES = {"KTD": "Kids are talking by the door.", "DSD": "Dogs are sitting by the door."}
RAV_INTENSITY = {"normal": "normal intensity", "strong": "strong intensity"}  # neutral clips have neither
NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                "eighteen", "nineteen", "twenty"]


@dataclass(frozen=True)
class Task:
    name: str
    media: str                       # row key of the input path: image, audio, video; video+audio or
                                     # audio+video = both, given to the model in that order
    label: str                       # key in row["labels"]
    question: str
    choices: dict = field(default_factory=dict)  # label value -> option text; empty = taken from the rows
    numbered: bool = True            # False = free answer: HBA one-word format, or a localizer prompt
    manifest: str = ""               # data/manifests/<manifest>.jsonl; empty = chosen by media
    same_items_as: str = ""          # task whose item sample and option orders this task reuses (T31)

    @property
    def key(self):
        """Seed name for the item sample and the option order."""
        return self.same_items_as or self.name

    def options(self, rows):
        if self.choices:
            return dict(self.choices)
        return {v: scene_text(v) if v.startswith("/") else v.replace("_", " ")
                for v in sorted({r["labels"][self.label] for r in rows})}

    def manifest_name(self):
        return self.manifest or {"image": "places", "audio": "cremad", "video": "cremad",
                                 "video+audio": "cremad", "audio+video": "cremad"}[self.media]

    def path(self, row):
        """The input path, or for two media the pair of paths in the order the task names them."""
        return tuple(row[m] for m in self.media.split("+")) if "+" in self.media else row[self.media]

    def n_media(self):
        return len(self.media.split("+"))


TASKS = {t.name: t for t in [
    Task("scene", "image", "scene", "Look at the image and choose the type of place shown:"),
    Task("object", "image", "object", "Look at the image and choose the object shown:", manifest="objects"),
    # Localizer prompts (Honarmand et al.): one fixed neutral prompt for target and control stimuli.
    Task("describe_scene", "image", "scene", "Describe the image.", numbered=False),
    Task("describe_object", "image", "object", "Describe the image.", numbered=False, manifest="objects"),
    Task("describe_face", "video", "emotion", "Describe the video.", numbered=False),
    Task("describe_voice", "audio", "emotion", "Describe the audio.", numbered=False),
    Task("face_emotion", "video", "emotion",
         "Watch the video of the person's face and choose the emotion the person is expressing:", EMOTIONS),
    Task("voice_emotion", "audio", "emotion",
         "Listen to the speech clip and choose the correct emotion of the speaker:", EMOTIONS),
    Task("face_sex", "video", "sex", "Watch the video and choose the sex of the person:", SEXES),
    Task("voice_sex", "audio", "sex", "Listen to the speech clip and choose the sex of the speaker:", SEXES),
    Task("face_age", "video", "age_group", "Watch the video and choose the age group of the person:", AGE_GROUPS),
    Task("voice_age", "audio", "age_group",
         "Listen to the speech clip and choose the age group of the speaker:", AGE_GROUPS),
    Task("voice_sentence", "audio", "sentence",
         "Listen to the speech clip and choose the sentence the speaker said:", SENTENCES),
    Task("voice_emotion_hba", "audio", "emotion",
         "{transcript}\nThe above is a speech recording along with the transcript from a clinical context. "
         "What emotion is the speaker expressing? Answer with one word from the following: "
         + ", ".join(HBA_EMOTIONS.values()), HBA_EMOTIONS, numbered=False),
]}

# T20: the same questions on RAVDESS (new actors); only the data changes.
TASKS.update({f"rav_{n}": replace(TASKS[n], name=f"rav_{n}", manifest="ravdess")
              for n in ("face_emotion", "voice_emotion", "face_sex", "voice_sex")})
TASKS.update({t.name: t for t in [
    Task("rav_face_intensity", "video", "intensity",
         "Watch the video of the person's face and choose how strongly the person expresses the emotion:",
         RAV_INTENSITY, manifest="ravdess"),
    Task("rav_voice_intensity", "audio", "intensity",
         "Listen to the speech clip and choose how strongly the speaker expresses the emotion:",
         RAV_INTENSITY, manifest="ravdess")]})
# T21: one clip's silent video and its audio track together; does one modality cover for the other?
TASKS["av_emotion"] = Task("av_emotion", "video+audio", "emotion",
                           "Watch the video of the person's face, listen to the speech, and choose the emotion "
                           "the person is expressing:", EMOTIONS)
TASKS["rav_av_emotion"] = replace(TASKS["av_emotion"], name="rav_av_emotion", manifest="ravdess")
# T30: conflict clips (adl.conflict): the silent video of one clip with the audio of another clip of the same
# actor and sentence, spoken with a different emotion. The label is the emotion of the face; the report reads
# both emotions from the item id. conflict_emotion5 drops the neutral option and the neutral clips.
# conflict_face_only / conflict_voice_only show one of the two clips alone (intact model only): is each
# clip recognised by itself?
EMOTIONS5 = {k: v for k, v in EMOTIONS.items() if k != "NEU"}
TASKS["conflict_emotion"] = replace(TASKS["av_emotion"], name="conflict_emotion", label="face_emotion",
                                    manifest="cremad_conflict")
TASKS["conflict_emotion5"] = replace(TASKS["conflict_emotion"], name="conflict_emotion5", choices=EMOTIONS5,
                                     manifest="cremad_conflict5")
TASKS["conflict_face_only"] = replace(TASKS["face_emotion"], name="conflict_face_only", label="face_emotion",
                                      manifest="cremad_conflict")
TASKS["conflict_voice_only"] = replace(TASKS["voice_emotion"], name="conflict_voice_only", label="voice_emotion",
                                       manifest="cremad_conflict")
# T31: the audio before the video, on the same items and option orders as the video-first task.
TASKS["av_emotion_af"] = replace(TASKS["av_emotion"], name="av_emotion_af", media="audio+video",
                                 same_items_as="av_emotion")
TASKS["conflict_emotion_af"] = replace(TASKS["conflict_emotion"], name="conflict_emotion_af", media="audio+video",
                                       same_items_as="conflict_emotion")
TASKS["rav_voice_sentence"] = replace(TASKS["voice_sentence"], name="rav_voice_sentence", manifest="ravdess",
                                      choices=RAV_SENTENCES)


def scene_text(category):
    """'/a/apartment_building/outdoor' -> 'apartment building (outdoor)'."""
    parts = category.strip("/").split("/")[1:]
    name = parts[0].replace("_", " ")
    return f"{name} ({' '.join(parts[1:]).replace('_', ' ')})" if len(parts) > 1 else name


def option_order(task, row_id, values):
    """Per-item shuffled option order. Seeded by task and item, so every condition sees the same order."""
    return random.Random(f"{task.key}|{row_id}").sample(sorted(values), len(values))


def prompt(task, row, options, order):
    if not task.numbered:
        if "{transcript}" in task.question:
            return task.question.format(transcript=SENTENCES[row["labels"]["sentence"]])
        return task.question
    lines = "\n".join(f"{i}: {options[v]}" for i, v in enumerate(order, 1))
    return f"{task.question}\n{lines}\nAnswer with the option index only."


def _norm(text):
    return re.sub(r"\s+", " ", text.lower()).strip(" .,:;!?\"'()[]")


def _last_text_match(s, options, order):
    hits = [(m.start(), v) for v in order
            for m in re.finditer(r"\b" + re.escape(_norm(options[v])) + r"\b", s)]
    return max(hits)[1] if hits else None


def parse(task, text, options, order):
    """Map a generation to a label value, or None (invalid).

    Numbered tasks follow Zhao et al. A.2: last in-range integer, then spelled-out number,
    then option text. The spelled-number step is skipped when an option text itself contains
    a number word (CREMA-D "It's eleven o'clock"), so an echoed sentence is not misread.
    """
    s = _norm(text)
    if not task.numbered:
        if s in {_norm(options[v]): v for v in order}:
            return {_norm(options[v]): v for v in order}[s]
        return _last_text_match(s, options, order)
    n = len(order)
    nums = [int(x) for x in re.findall(r"\d+", s) if 1 <= int(x) <= n]
    if nums:
        return order[nums[-1] - 1]
    option_words = set(" ".join(_norm(options[v]) for v in order).split())
    if not option_words & set(NUMBER_WORDS[:n]):
        spelled = [NUMBER_WORDS.index(w) + 1 for w in re.findall(r"[a-z]+", s) if w in NUMBER_WORDS[:n]]
        if spelled:
            return order[spelled[-1] - 1]
    return _last_text_match(s, options, order)
