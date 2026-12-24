"""Shared fixtures. Tests that need the raw CSV files are skipped until those are downloaded."""

from pathlib import Path

import pytest

from pdm.data.acquisition import missing_files

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    if missing_files(RAW_DIR):
        pytest.skip("raw data not found, run python scripts/download_data.py")
    return RAW_DIR
