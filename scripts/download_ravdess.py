"""Download the RAVDESS speech audio from Zenodo and unpack it under data/.

    python scripts/download_ravdess.py [--data-dir data]

The archive (Audio_Speech_Actors_01-24.zip, 208 MB) is checked against the
MD5 published on Zenodo. RAVDESS is licensed CC BY-NC-SA 4.0; see README.
"""

import argparse

from ser.download import EXPECTED_CLIPS, fetch_ravdess
from ser.ravdess import find_speech_clips

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--data-dir", default="data")
args = parser.parse_args()

audio_dir = fetch_ravdess(args.data_dir)
n = len(find_speech_clips(audio_dir))
if n != EXPECTED_CLIPS:
    raise SystemExit(f"expected {EXPECTED_CLIPS} speech clips, found {n}")
print(f"OK: {n} speech clips from 24 actors")
