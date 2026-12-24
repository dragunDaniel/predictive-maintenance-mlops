"""Print the evidence behind the feature windows, as cited in docs/adr/0003-feature-windows.md."""

import sys
from pathlib import Path

import pandas as pd

from pdm.features.analysis import compare_windows, count_shifts

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> int:
    try:
        inputs = pd.read_parquet(PROCESSED_DIR / "inputs.parquet")
        targets = pd.read_parquet(PROCESSED_DIR / "targets.parquet")
    except FileNotFoundError as error:
        print(f"ERROR: {error}\nRun scripts/build_dataset.py first.", file=sys.stderr)
        return 1

    print(compare_windows(inputs, targets).round(3).to_string())
    print()
    print(count_shifts(inputs, targets).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
