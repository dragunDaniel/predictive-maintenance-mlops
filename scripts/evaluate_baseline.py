"""Score the baseline rules on the validation period."""

import sys
from pathlib import Path

import pandas as pd

from pdm.models.baseline import baseline_alarms
from pdm.models.evaluation import score_alarms

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> int:
    try:
        inputs = pd.read_parquet(PROCESSED_DIR / "inputs.parquet")
        targets = pd.read_parquet(PROCESSED_DIR / "targets.parquet")
    except FileNotFoundError as error:
        print(f"ERROR: {error}\nRun scripts/build_dataset.py first.", file=sys.stderr)
        return 1

    alarms = baseline_alarms(inputs)
    scores = [score_alarms(targets, alarms[rule], "validation") for rule in alarms]
    print(pd.DataFrame(scores, index=alarms.columns).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
