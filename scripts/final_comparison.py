"""Compare the main model with the error rule on the test months, kept for this one measurement.

Do not use it to choose or tune a model. That is what the months in evaluate_model.py are for.
"""

import sys
from pathlib import Path

import pandas as pd

from pdm.data.etl import COMPONENTS
from pdm.models.baseline import baseline_alarms
from pdm.models.evaluation import PERIODS, score_alarms
from pdm.models.training import fit_model, model_alarms

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> int:
    try:
        inputs = pd.read_parquet(PROCESSED_DIR / "inputs.parquet")
        features = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        targets = pd.read_parquet(PROCESSED_DIR / "targets.parquet")
    except FileNotFoundError as error:
        print(f"ERROR: {error}\nRun scripts/build_dataset.py first.", file=sys.stderr)
        return 1

    # The model that was validated, not fitted again with the validation months.
    model = fit_model(features, targets, cutoff=PERIODS["validation"][0])
    alarms = model_alarms(model, features)
    scores = {
        "error rule": score_alarms(targets, baseline_alarms(inputs)["error"], "test"),
        "model": score_alarms(targets, alarms.any(axis=1), "test"),
    }
    for component in COMPONENTS:
        scores[component] = score_alarms(targets, alarms[component], "test", [component])
    print(pd.DataFrame(scores.values(), index=list(scores)).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
