"""Build the inputs, targets and features tables in data/processed/ from the raw files."""

import sys
from pathlib import Path

from pdm.data.acquisition import verify_manifest
from pdm.data.etl import build_inputs, build_targets
from pdm.data.schemas import RAW_SCHEMAS, RawDataError, load_raw_table
from pdm.features.windows import build_features

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def main() -> int:
    try:
        verify_manifest(RAW_DIR)
        raw = {name: load_raw_table(RAW_DIR, name) for name in RAW_SCHEMAS}
        inputs = build_inputs(raw)
        tables = {
            "inputs": inputs,
            "targets": build_targets(raw),
            "features": build_features(inputs),
        }
    except RawDataError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = PROCESSED_DIR / f"{name}.parquet"
        table.to_parquet(path, index=False)
        print(f"{path}: {len(table):,} rows, {table.shape[1]} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
