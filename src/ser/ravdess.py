"""RAVDESS file names and clip metadata.

Every RAVDESS file name has seven two-digit fields, for example
``03-01-06-01-02-01-12.wav``:

    modality - vocal channel - emotion - intensity - statement - repetition - actor

The emotion label and the speaker both come from the file name, so parsing it
correctly is what keeps the labels right and the speaker folds honest.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MODALITIES = {"01": "audio-video", "02": "video-only", "03": "audio-only"}
VOCAL_CHANNELS = {"01": "speech", "02": "song"}
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
INTENSITIES = {"01": "normal", "02": "strong"}
STATEMENTS = {"01": "Kids are talking by the door", "02": "Dogs are sitting by the door"}
REPETITIONS = {"01": "first", "02": "second"}
N_ACTORS = 24

# Alphabetical, which is also the order scikit-learn's LabelEncoder uses.
CLASS_NAMES = sorted(EMOTIONS.values())


def parse_filename(name: str | Path) -> dict:
    """Return the metadata coded in a RAVDESS file name.

    Raises ValueError for anything that is not a well-formed RAVDESS name.
    Odd-numbered actors are male, even-numbered actors are female.
    """
    path = Path(name)
    parts = path.stem.split("-")
    if len(parts) != 7 or not all(len(p) == 2 and p.isdigit() for p in parts):
        raise ValueError(f"not a RAVDESS file name: {path.name}")
    modality, channel, emotion, intensity, statement, repetition, actor = parts

    fields = [
        ("modality", modality, MODALITIES),
        ("vocal channel", channel, VOCAL_CHANNELS),
        ("emotion", emotion, EMOTIONS),
        ("intensity", intensity, INTENSITIES),
        ("statement", statement, STATEMENTS),
        ("repetition", repetition, REPETITIONS),
    ]
    for field, code, table in fields:
        if code not in table:
            raise ValueError(f"unknown {field} code {code!r} in {path.name}")
    # Neutral has no strong version in RAVDESS.
    if emotion == "01" and intensity == "02":
        raise ValueError(f"neutral clips have no strong intensity: {path.name}")

    actor_id = int(actor)
    if not 1 <= actor_id <= N_ACTORS:
        raise ValueError(f"actor {actor_id} is outside 1-{N_ACTORS}: {path.name}")

    return {
        "file_name": path.name,
        "modality": MODALITIES[modality],
        "vocal_channel": VOCAL_CHANNELS[channel],
        "emotion": EMOTIONS[emotion],
        "intensity": INTENSITIES[intensity],
        "statement": int(statement),
        "repetition": int(repetition),
        "actor_id": actor_id,
        "gender": "male" if actor_id % 2 else "female",
    }


def find_speech_clips(root: str | Path) -> list[Path]:
    """All audio-only speech clips under ``root``, ordered by actor, then file name."""
    clips = []
    for path in Path(root).rglob("*.wav"):
        meta = parse_filename(path)
        if meta["modality"] == "audio-only" and meta["vocal_channel"] == "speech":
            clips.append((meta["actor_id"], path.name, path))
    return [path for _, _, path in sorted(clips)]


def metadata_table(paths) -> pd.DataFrame:
    """One row of parsed metadata per clip, in the order given."""
    return pd.DataFrame([parse_filename(p) for p in paths])
