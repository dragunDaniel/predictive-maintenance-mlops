"""The raw tables load with the expected structure, and anything else is rejected."""

import pandas as pd
import pytest

from pdm.data.schemas import RAW_SCHEMAS, RawDataError, load_raw_table


@pytest.mark.parametrize("table", RAW_SCHEMAS)
def test_raw_table_loads_with_its_schema(raw_dir, table):
    frame = load_raw_table(raw_dir, table)
    assert len(frame) > 0
    assert list(frame.columns) == list(RAW_SCHEMAS[table].dtypes)


def test_unexpected_column_is_rejected(raw_dir, tmp_path):
    machines = pd.read_csv(raw_dir / "PdM_machines.csv").rename(columns={"age": "years"})
    machines.to_csv(tmp_path / "PdM_machines.csv", index=False)
    with pytest.raises(RawDataError, match="PdM_machines.csv"):
        load_raw_table(tmp_path, "machines")


def test_unexpected_timestamp_format_is_rejected(raw_dir, tmp_path):
    failures = pd.read_csv(raw_dir / "PdM_failures.csv")
    failures["datetime"] = failures["datetime"].str.replace("-", "/")
    failures.to_csv(tmp_path / "PdM_failures.csv", index=False)
    with pytest.raises(RawDataError, match="PdM_failures.csv"):
        load_raw_table(tmp_path, "failures")
