"""Score the main model against the error rule, always fitted on the months before each period."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.tree import export_text

from pdm.data.etl import COMPONENTS
from pdm.models.baseline import baseline_alarms
from pdm.models.evaluation import BACKTEST, PERIODS, score_alarms
from pdm.models.training import SIGNALS, fit_model, model_alarms

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def main() -> int:
    try:
        inputs = pd.read_parquet(PROCESSED_DIR / "inputs.parquet")
        features = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        targets = pd.read_parquet(PROCESSED_DIR / "targets.parquet")
    except FileNotFoundError as error:
        print(f"ERROR: {error}\nRun scripts/build_dataset.py first.", file=sys.stderr)
        return 1

    rule = baseline_alarms(inputs)["error"]
    scores = {}
    for period in (*BACKTEST, "validation"):
        model = fit_model(features, targets, cutoff=PERIODS[period][0])
        alarms = model_alarms(model, features)
        scores[period, "error rule"] = score_alarms(targets, rule, period)
        scores[period, "model"] = score_alarms(targets, alarms.any(axis=1), period)
    for component in COMPONENTS:
        scores["validation", component] = score_alarms(
            targets, alarms[component], "validation", [component]
        )
    print(pd.DataFrame(scores.values(), index=pd.MultiIndex.from_tuples(scores)).to_string())

    print("\nFinal trees. Weights are training hours without and with a failure ahead.")
    for component, tree in zip(COMPONENTS, model.estimators_, strict=True):
        text = export_text(tree, feature_names=SIGNALS, decimals=1, show_weights=True)
        print(f"\n{component}\n{text}", end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
