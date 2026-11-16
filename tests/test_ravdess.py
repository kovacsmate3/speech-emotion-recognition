import pytest

from ser.ravdess import CLASS_NAMES, find_speech_clips, metadata_table, parse_filename


def test_parses_every_field():
    meta = parse_filename("03-01-06-01-02-01-12.wav")
    assert meta == {
        "file_name": "03-01-06-01-02-01-12.wav",
        "modality": "audio-only",
        "vocal_channel": "speech",
        "emotion": "fearful",
        "intensity": "normal",
        "statement": 2,
        "repetition": 1,
        "actor_id": 12,
        "gender": "female",
    }


@pytest.mark.parametrize("code, emotion", [
    ("01", "neutral"), ("02", "calm"), ("03", "happy"), ("04", "sad"),
    ("05", "angry"), ("06", "fearful"), ("07", "disgust"), ("08", "surprised"),
])
def test_emotion_codes(code, emotion):
    intensity = "01" if code == "01" else "02"
    assert parse_filename(f"03-01-{code}-{intensity}-01-01-01.wav")["emotion"] == emotion


def test_actor_number_gives_gender():
    assert parse_filename("03-01-05-02-01-01-01.wav")["gender"] == "male"
    assert parse_filename("03-01-05-02-01-01-24.wav")["gender"] == "female"


def test_accepts_full_paths():
    meta = parse_filename("data/ravdess/Actor_07/03-01-08-02-02-02-07.wav")
    assert meta["actor_id"] == 7 and meta["file_name"] == "03-01-08-02-02-02-07.wav"


@pytest.mark.parametrize("name", [
    "03-01-06-01-02-01.wav",          # six fields
    "03-01-06-01-02-01-12-01.wav",    # eight fields
    "03-01-6-01-02-01-12.wav",        # one-digit field
    "03-01-xx-01-02-01-12.wav",       # not a number
    "04-01-06-01-02-01-12.wav",       # unknown modality
    "03-03-06-01-02-01-12.wav",       # unknown vocal channel
    "03-01-09-01-02-01-12.wav",       # unknown emotion
    "03-01-06-03-02-01-12.wav",       # unknown intensity
    "03-01-06-01-03-01-12.wav",       # unknown statement
    "03-01-06-01-02-03-12.wav",       # unknown repetition
    "03-01-06-01-02-01-00.wav",       # actor 0
    "03-01-06-01-02-01-25.wav",       # actor 25
    "03-01-01-02-01-01-01.wav",       # strong neutral does not exist
])
def test_rejects_malformed_names(name):
    with pytest.raises(ValueError):
        parse_filename(name)


def test_class_names_are_alphabetical():
    assert CLASS_NAMES == sorted(CLASS_NAMES)
    assert len(CLASS_NAMES) == 8


def test_find_speech_clips_skips_song_and_orders_by_actor(tmp_path):
    names = [
        ("Actor_10", "03-01-02-01-01-01-10.wav"),
        ("Actor_02", "03-01-03-01-01-01-02.wav"),
        ("Actor_02", "03-01-01-01-01-01-02.wav"),
        ("Actor_02", "03-02-03-01-01-01-02.wav"),   # song: skipped
    ]
    for folder, name in names:
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_bytes(b"")
    found = [p.name for p in find_speech_clips(tmp_path)]
    assert found == ["03-01-01-01-01-01-02.wav", "03-01-03-01-01-01-02.wav",
                     "03-01-02-01-01-01-10.wav"]
    assert list(metadata_table(found)["actor_id"]) == [2, 2, 10]
