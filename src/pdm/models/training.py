"""Fit the main model, one small decision tree per component, save it and raise its alarms.

The reasons are in docs/adr/0004-main-model.md.
"""

import pickle
import warnings
from pathlib import Path

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier

from pdm.data.audit import HOUR, KEY
from pdm.data.etl import COMPONENTS, ERROR_TYPES
from pdm.features.windows import ERROR_WINDOW, SENSOR_WINDOWS, SENSORS
from pdm.models.evaluation import HORIZON_HOURS

SIGNALS = [
    *(f"{sensor}_mean_{hours}h" for hours in SENSOR_WINDOWS for sensor in SENSORS),
    *(f"{error}_count_{ERROR_WINDOW}h" for error in ERROR_TYPES),
]

TREE = DecisionTreeClassifier(max_depth=2, random_state=0)


def fit_model(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    cutoff: pd.Timestamp,
    classifier: ClassifierMixin = TREE,
) -> MultiOutputClassifier:
    """Fit one classifier per component using only what was known before the cutoff.

    A row is used if the 48 hours after it end before the cutoff, so its outcome is settled.
    Failure hours and rows with an incomplete window are left out.
    """
    if not features[KEY].equals(targets[KEY]):
        raise ValueError("features and targets need the same rows, in the same order")
    rows = (
        (targets["datetime"] < cutoff - HORIZON_HOURS * HOUR)
        & ~targets["failure_hour"]
        & features[SIGNALS].notna().all(axis=1)
    )
    fails_soon = targets[[f"hours_to_{component}" for component in COMPONENTS]] <= HORIZON_HOURS
    return MultiOutputClassifier(classifier).fit(features.loc[rows, SIGNALS], fails_soon[rows])


def model_alarms(model: MultiOutputClassifier, features: pd.DataFrame) -> pd.DataFrame:
    """Return one boolean column per component, true when it is more likely than not to fail soon.

    Rows with an incomplete window raise no alarm.
    """
    complete = features[SIGNALS].notna().all(axis=1)
    alarms = pd.DataFrame(False, index=features.index, columns=list(COMPONENTS))
    alarms[complete] = model.predict(features.loc[complete, SIGNALS])
    return alarms


def failure_probability(model: MultiOutputClassifier, features: pd.DataFrame) -> pd.DataFrame:
    """Return the chance that each component fails soon. Every window has to be complete.

    It is the share of the training hours in the same branch of the tree that came before a failure.
    """
    chances = model.predict_proba(features[SIGNALS])
    columns = {component: p[:, 1] for component, p in zip(COMPONENTS, chances, strict=True)}
    return pd.DataFrame(columns, index=features.index)


def save_model(model: MultiOutputClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))


def load_model(path: Path) -> MultiOutputClassifier:
    """Open a file written by ``save_model``, and no other: a pickle file can run any code.

    A model saved with another version of scikit-learn is refused, because it could answer
    something else.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return pickle.loads(path.read_bytes())
