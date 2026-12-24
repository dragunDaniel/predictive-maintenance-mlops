"""Summarize the recent past of each machine in windows that end at the current hour.

The reasons are in docs/adr/0003-feature-windows.md.
"""

import pandas as pd

from pdm.data.audit import KEY
from pdm.data.etl import ERROR_TYPES

SENSORS = ("volt", "rotate", "pressure", "vibration")
SENSOR_WINDOWS = (3, 12)  # hours
ERROR_WINDOW = 24  # hours


def build_features(inputs: pd.DataFrame) -> pd.DataFrame:
    """Return, for each input row, every feature that the main model may use.

    The two keys only identify the row. Using them as features would reveal the visit calendar.
    """
    machines = inputs.set_index(KEY)[["model", "age"]]
    return pd.concat([summarize_windows(inputs), machines], axis=1).reset_index()


def summarize_windows(inputs: pd.DataFrame) -> pd.DataFrame:
    """Return the sensor averages and the error counts of each input row, indexed by its keys.

    A window is left missing until the machine has a reading for each of its hours.
    """
    history = inputs.set_index("datetime").groupby("machineID")
    averages = [
        history[list(SENSORS)].rolling(f"{hours}h", min_periods=hours).mean()
        for hours in SENSOR_WINDOWS
    ]
    errors = history[list(ERROR_TYPES)].rolling(f"{ERROR_WINDOW}h", min_periods=ERROR_WINDOW).sum()
    columns = [
        *(a.add_suffix(f"_mean_{h}h") for a, h in zip(averages, SENSOR_WINDOWS, strict=True)),
        errors.add_suffix(f"_count_{ERROR_WINDOW}h"),
    ]
    return pd.concat(columns, axis=1)
