"""Download the raw dataset into data/raw and verify it against data/raw/manifest.json.

Files already present are not downloaded again. The first run records the manifest;
later runs fail if any file differs from it.
"""

import sys
from pathlib import Path

from pdm.data.acquisition import (
    ARCHIVE_URL,
    MANIFEST_NAME,
    download_files,
    missing_files,
    verify_manifest,
    write_manifest,
)
from pdm.data.schemas import RawDataError

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> int:
    manifest_path = RAW_DIR / MANIFEST_NAME
    try:
        missing = missing_files(RAW_DIR)
        if missing:
            print(f"Downloading {', '.join(missing)}\n  from {ARCHIVE_URL}")
            download_files(RAW_DIR, missing)
        if manifest_path.exists():
            manifest, outcome = verify_manifest(RAW_DIR), "verified against"
        else:
            manifest, outcome = write_manifest(RAW_DIR), "recorded in"
    except RawDataError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    for name, entry in manifest["files"].items():
        print(f"{name:<18} {entry['bytes']:>11,} bytes  {entry['sha256']}")
    print(f"OK: {len(manifest['files'])} files {outcome} {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
