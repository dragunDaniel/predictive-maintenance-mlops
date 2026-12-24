"""Structure of the five raw tables, and a loader that enforces it."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


class RawDataError(Exception):
    """The raw files could not be obtained or are not the expected ones."""


@dataclass(frozen=True)
class TableSchema:
    """Columns in file order with the type pandas detects, and the columns that identify a row."""

    file_name: str
    dtypes: dict[str, str]
    primary_key: tuple[str, ...]


RAW_SCHEMAS = {
    "telemetry": TableSchema(
        file_name="PdM_telemetry.csv",
        dtypes={
            "datetime": "str",
            "machineID": "int64",
            "volt": "float64",
            "rotate": "float64",
            "pressure": "float64",
            "vibration": "float64",
        },
        primary_key=("machineID", "datetime"),
    ),
    "errors": TableSchema(
        file_name="PdM_errors.csv",
        dtypes={"datetime": "str", "machineID": "int64", "errorID": "str"},
        primary_key=("machineID", "datetime", "errorID"),
    ),
    "maint": TableSchema(
        file_name="PdM_maint.csv",
        dtypes={"datetime": "str", "machineID": "int64", "comp": "str"},
        primary_key=("machineID", "datetime", "comp"),
    ),
    "failures": TableSchema(
        file_name="PdM_failures.csv",
        dtypes={"datetime": "str", "machineID": "int64", "failure": "str"},
        primary_key=("machineID", "datetime", "failure"),
    ),
    "machines": TableSchema(
        file_name="PdM_machines.csv",
        dtypes={"machineID": "int64", "model": "str", "age": "int64"},
        primary_key=("machineID",),
    ),
}


def load_raw_table(raw_dir: Path, table: str) -> pd.DataFrame:
    """Load one raw table. Fail if its columns, types or timestamps are not the expected ones."""
    schema = RAW_SCHEMAS[table]
    frame = pd.read_csv(raw_dir / schema.file_name)
    detected = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    if list(detected.items()) != list(schema.dtypes.items()):
        raise RawDataError(f"{schema.file_name}: expected {schema.dtypes}, found {detected}")
    if "datetime" in frame:
        try:
            frame["datetime"] = pd.to_datetime(frame["datetime"], format=TIMESTAMP_FORMAT)
        except ValueError as error:
            raise RawDataError(f"{schema.file_name}: {error}") from error
    return frame
