import hashlib
import zipfile

import pytest

from ser import download


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_md5_of_matches_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc" * 1000)
    assert download.md5_of(f, chunk=7) == hashlib.md5(b"abc" * 1000).hexdigest()


def test_fetch_downloads_checks_and_unpacks(tmp_path):
    src = tmp_path / "src.zip"
    md5 = make_zip(src, {
        "Actor_01/03-01-01-01-01-01-01.wav": b"RIFF",
        "Actor_01/notes.txt": b"ignored",
    })
    audio = download.fetch_ravdess(tmp_path / "data", url=src.as_uri(), expected_md5=md5)
    assert (audio / "Actor_01" / "03-01-01-01-01-01-01.wav").read_bytes() == b"RIFF"
    assert not (audio / "Actor_01" / "notes.txt").exists()


def test_existing_archive_with_right_md5_is_not_downloaded_again(tmp_path):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    archive = data / "raw" / download.ARCHIVE_NAME
    md5 = make_zip(archive, {"Actor_02/03-01-02-01-01-01-02.wav": b"RIFF"})
    download.fetch_ravdess(data, url="http://invalid.invalid/never-used", expected_md5=md5)
    assert (data / "ravdess" / "Actor_02" / "03-01-02-01-01-01-02.wav").exists()


def test_wrong_md5_is_rejected_and_nothing_kept(tmp_path):
    src = tmp_path / "src.zip"
    make_zip(src, {"Actor_01/03-01-01-01-01-01-01.wav": b"RIFF"})
    with pytest.raises(RuntimeError, match="MD5 mismatch"):
        download.fetch_ravdess(tmp_path / "data", url=src.as_uri(), expected_md5="0" * 32)
    assert not any((tmp_path / "data" / "raw").iterdir())


def test_paths_escaping_the_folder_are_refused(tmp_path):
    bad = tmp_path / "bad.zip"
    make_zip(bad, {"../evil.wav": b"x"})
    with pytest.raises(RuntimeError, match="unsafe path"):
        download.extract_wavs(bad, tmp_path / "out")
    assert not (tmp_path / "evil.wav").exists()


def test_published_checksum_is_recorded():
    assert len(download.ARCHIVE_MD5) == 32
    assert download.ARCHIVE_URL.startswith("https://zenodo.org/records/1188976/")
