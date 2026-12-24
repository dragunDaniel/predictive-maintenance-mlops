"""Fit the main model on the training months and save it to models/main_model.pkl."""

import sys
from pathlib import Path

import pandas as pd

from pdm.models.evaluation import PERIODS
from pdm.models.training import fit_model, save_model

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "main_model.pkl"


def main() -> int:
    try:
        features = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        targets = pd.read_parquet(PROCESSED_DIR / "targets.parquet")
    except FileNotFoundError as error:
        print(f"ERROR: {error}\nRun scripts/build_dataset.py first.", file=sys.stderr)
        return 1

    # The model that was measured. Later months are left out so that its scores still describe it.
    model = fit_model(features, targets, cutoff=PERIODS["validation"][0])
    save_model(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
