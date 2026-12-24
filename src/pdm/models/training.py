"""Fit the main model, one small decision tree per component, and raise its alarms.

The reasons are in docs/adr/0004-main-model.md.
"""

import pandas as pd
from sklearn.base import ClassifierMixin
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
