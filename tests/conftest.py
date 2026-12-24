"""Shared fixtures. Tests that need the raw CSV files are skipped until those are downloaded."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from pdm.data.acquisition import missing_files
from pdm.data.etl import build_inputs, build_targets
from pdm.data.schemas import RAW_SCHEMAS, load_raw_table
from pdm.features.windows import build_features

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    if missing_files(RAW_DIR):
        pytest.skip("raw data not found, run python scripts/download_data.py")
    return RAW_DIR


@pytest.fixture(scope="session")
def tables(raw_dir) -> dict[str, pd.DataFrame]:
    return {name: load_raw_table(raw_dir, name) for name in RAW_SCHEMAS}


@pytest.fixture(scope="session")
def known_at(tables) -> Callable[[pd.Timestamp], dict[str, pd.DataFrame]]:
    """Return a function that gives the raw tables without anything stamped after a moment."""

    def cut(moment: pd.Timestamp) -> dict[str, pd.DataFrame]:
        return {
            name: table[table["datetime"] <= moment] if "datetime" in table else table
            for name, table in tables.items()
        }

    return cut


@pytest.fixture(scope="session")
def inputs(tables) -> pd.DataFrame:
    return build_inputs(tables)


@pytest.fixture(scope="session")
def targets(tables) -> pd.DataFrame:
    return build_targets(tables)


@pytest.fixture(scope="session")
def features(inputs) -> pd.DataFrame:
    return build_features(inputs)
