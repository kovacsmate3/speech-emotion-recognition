"""Extract eGeMAPSv02 functionals and frame features (LLDs) with openSMILE.

    python scripts/extract_features.py [--audio-dir data/ravdess] [--out data/features] [--jobs 4]

Writes functionals.csv, llds.npz and lld_columns.txt to --out. Takes a few
minutes for the 1,440 clips.
"""

import argparse

from ser import features
from ser.ravdess import find_speech_clips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio-dir", default="data/ravdess")
    parser.add_argument("--out", default="data/features")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    clips = find_speech_clips(args.audio_dir)
    print(f"{len(clips)} clips")
    functionals, llds, columns = features.extract(clips, n_jobs=args.jobs)
    features.save(args.out, functionals, llds, columns)
    print(f"functionals: {functionals.shape[0]} clips x {functionals.shape[1] - 1} features")
    print(f"LLDs: {len(llds)} sequences x {len(columns)} features per frame")


if __name__ == "__main__":  # worker processes on Windows re-import this file
    main()
