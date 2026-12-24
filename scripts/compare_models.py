"""Compare classifiers inside the training months, as cited in docs/adr/0004-main-model.md."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm.models.evaluation import BACKTEST, PERIODS, score_alarms
from pdm.models.training import TREE, fit_model, model_alarms

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

CLASSIFIERS = {
    "tree, 1 level": clone(TREE).set_params(max_depth=1),
    "tree, 2 levels": TREE,
    "tree, 3 levels": clone(TREE).set_params(max_depth=3),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "boosted trees": HistGradientBoostingClassifier(random_state=0),
}


def main() -> int:
    try:
        features = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        targets = pd.read_parquet(PROCESSED_DIR / "targets.parquet")
    except FileNotFoundError as error:
        print(f"ERROR: {error}\nRun scripts/build_dataset.py first.", file=sys.stderr)
        return 1

    scores = {}
    for name, classifier in CLASSIFIERS.items():
        for period in BACKTEST:
            model = fit_model(features, targets, PERIODS[period][0], classifier)
            alarm = model_alarms(model, features).any(axis=1)
            scores[name, period] = score_alarms(targets, alarm, period)
    print(pd.DataFrame(scores.values(), index=pd.MultiIndex.from_tuples(scores)).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
