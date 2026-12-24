"""Integrity of the raw files and of the code that downloads and verifies them."""

import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest

from pdm.data import acquisition
from pdm.data.acquisition import RAW_FILES, download_files, verify_manifest, write_manifest
from pdm.data.schemas import RawDataError

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "manifest.json"
MACHINES = "PdM_machines.csv"


@pytest.fixture
def one_file_dir(raw_dir, tmp_path, monkeypatch) -> Path:
    """A folder with the smallest real file and its manifest, safe to damage."""
    monkeypatch.setattr(acquisition, "RAW_FILES", (MACHINES,))
    shutil.copy(raw_dir / MACHINES, tmp_path)
    write_manifest(tmp_path)
    return tmp_path


@pytest.fixture
def local_archive(raw_dir, tmp_path, monkeypatch) -> Path:
    """An archive with one real file, served from disk in place of the Kaggle one."""
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(raw_dir / MACHINES, MACHINES)
    monkeypatch.setattr(acquisition, "ARCHIVE_URL", archive.as_uri())
    return archive


def test_manifest_has_a_checksum_for_every_raw_file():
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    assert set(files) == set(RAW_FILES)
    for entry in files.values():
        assert entry["bytes"] > 0
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])


def test_raw_files_match_the_manifest(raw_dir):
    verify_manifest(raw_dir)


def test_changed_file_is_rejected(one_file_dir):
    path = one_file_dir / MACHINES
    content = path.read_bytes()
    path.write_bytes(content.replace(b"model3", b"model4", 1))
    assert path.stat().st_size == len(content)
    with pytest.raises(RawDataError, match=MACHINES):
        verify_manifest(one_file_dir)


def test_empty_file_is_rejected(one_file_dir):
    (one_file_dir / MACHINES).write_bytes(b"")
    with pytest.raises(RawDataError, match="is empty"):
        verify_manifest(one_file_dir)


def test_missing_file_is_rejected(one_file_dir):
    (one_file_dir / MACHINES).unlink()
    with pytest.raises(RawDataError, match="is missing"):
        verify_manifest(one_file_dir)


def test_download_extracts_the_original_bytes(raw_dir, local_archive, tmp_path):
    download_files(tmp_path, [MACHINES])
    assert (tmp_path / MACHINES).read_bytes() == (raw_dir / MACHINES).read_bytes()


def test_truncated_download_fails_and_leaves_no_csv(local_archive, tmp_path):
    local_archive.write_bytes(local_archive.read_bytes()[:-30])
    with pytest.raises(RawDataError, match="To get the files by hand"):
        download_files(tmp_path, [MACHINES])
    assert not list(tmp_path.glob("*.csv"))
