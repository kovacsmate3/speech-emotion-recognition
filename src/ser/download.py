"""Fetch the RAVDESS speech audio from its official Zenodo record.

RAVDESS is released under CC BY-NC-SA 4.0, so this repository does not
redistribute the audio. The archive is downloaded, checked against the MD5
published on Zenodo, and unpacked under ``data/``, which git ignores.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ZENODO_RECORD = "https://zenodo.org/records/1188976"
ARCHIVE_NAME = "Audio_Speech_Actors_01-24.zip"
ARCHIVE_URL = f"{ZENODO_RECORD}/files/{ARCHIVE_NAME}?download=1"
ARCHIVE_MD5 = "bc696df654c87fed845eb13823edef8a"
ARCHIVE_BYTES = 208_468_073
EXPECTED_CLIPS = 1440


def md5_of(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_md5: str) -> Path:
    """Download ``url`` to ``dest`` unless a file with the right MD5 is already there."""
    if dest.exists() and md5_of(dest) == expected_md5:
        print(f"{dest.name}: already downloaded, MD5 matches")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    actual = md5_of(partial)
    if actual != expected_md5:
        partial.unlink()
        raise RuntimeError(f"MD5 mismatch for {dest.name}: got {actual}, expected {expected_md5}")
    partial.replace(dest)
    return dest


def extract_wavs(archive: Path, out_dir: Path) -> int:
    """Unpack only the .wav members, refusing any path that would leave ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = PurePosixPath(member.filename)
            if member.is_dir() or name.suffix.lower() != ".wav":
                continue
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError(f"unsafe path in archive: {member.filename}")
            target = out_dir.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def fetch_ravdess(data_dir: str | Path = "data", url: str = ARCHIVE_URL,
                  expected_md5: str = ARCHIVE_MD5) -> Path:
    """Download (if needed) and unpack RAVDESS speech audio. Returns the audio folder."""
    data_dir = Path(data_dir)
    archive = download(url, data_dir / "raw" / ARCHIVE_NAME, expected_md5)
    audio_dir = data_dir / "ravdess"
    n = extract_wavs(archive, audio_dir)
    print(f"Unpacked {n} clips into {audio_dir}")
    return audio_dir
