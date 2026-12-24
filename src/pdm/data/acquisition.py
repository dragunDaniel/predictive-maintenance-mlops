"""Download the raw dataset and pin its content with a SHA-256 manifest."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from pdm.data.schemas import RAW_SCHEMAS, RawDataError

RAW_FILES = tuple(schema.file_name for schema in RAW_SCHEMAS.values())
MANIFEST_NAME = "manifest.json"

DATASET_PAGE = "https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance"
ARCHIVE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "arnabbiswas1/microsoft-azure-predictive-maintenance?datasetVersionNumber=3"
)
TIMEOUT_SECONDS = 60


def missing_files(raw_dir: Path) -> list[str]:
    """Return the names of the raw files that are not in ``raw_dir``."""
    return [name for name in RAW_FILES if not (raw_dir / name).is_file()]


def download_files(raw_dir: Path, names: list[str]) -> None:
    """Fetch the pinned archive and extract only ``names`` into ``raw_dir``."""
    try:
        with tempfile.TemporaryFile() as archive:
            with urllib.request.urlopen(ARCHIVE_URL, timeout=TIMEOUT_SECONDS) as response:
                shutil.copyfileobj(response, archive)
            with zipfile.ZipFile(archive) as bundle:
                for name in names:
                    _extract(bundle, name, raw_dir / name)
    except (OSError, zipfile.BadZipFile, KeyError) as error:
        raise RawDataError(
            f"Download failed: {error!r}\n"
            "To get the files by hand:\n"
            f"  1. Open {DATASET_PAGE} and press Download.\n"
            f"  2. Unzip the five PdM_*.csv files into {raw_dir}\n"
            "  3. Run scripts/download_data.py again. It skips the download and verifies the files."
        ) from error


def _extract(bundle: zipfile.ZipFile, name: str, destination: Path) -> None:
    # Write under a temporary name so an interrupted run never leaves a truncated CSV behind.
    partial = destination.with_suffix(".part")
    with bundle.open(name) as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target)
    partial.replace(destination)


def inventory(raw_dir: Path) -> dict[str, dict[str, int | str]]:
    """Return the size and SHA-256 of every raw file. Fail if any is missing or empty."""
    files = {}
    for name in RAW_FILES:
        path = raw_dir / name
        if not path.is_file():
            raise RawDataError(f"{path} is missing. Run scripts/download_data.py.")
        size = path.stat().st_size
        if size == 0:
            raise RawDataError(f"{path} is empty. Delete it and run scripts/download_data.py.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files[name] = {"bytes": size, "sha256": digest}
    return files


def write_manifest(raw_dir: Path) -> dict:
    """Record the current raw files as the reference version."""
    manifest = {"source": ARCHIVE_URL, "files": inventory(raw_dir)}
    text = json.dumps(manifest, indent=2) + "\n"
    (raw_dir / MANIFEST_NAME).write_text(text, encoding="utf-8", newline="\n")
    return manifest


def verify_manifest(raw_dir: Path) -> dict:
    """Return the manifest if every raw file matches it. Fail otherwise."""
    manifest_path = raw_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise RawDataError(f"{manifest_path} is missing. Run scripts/download_data.py.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = inventory(raw_dir)
    changed = [name for name in RAW_FILES if manifest["files"].get(name) != actual[name]]
    if changed:
        raise RawDataError(
            f"Content differs from {manifest_path}: {', '.join(changed)}. "
            "Delete those files and run scripts/download_data.py to restore them."
        )
    return manifest
