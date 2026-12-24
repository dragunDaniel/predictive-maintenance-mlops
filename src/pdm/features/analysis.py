"""Evidence behind the feature windows, taken from the training months only.

The conclusions are in docs/adr/0003-feature-windows.md.
"""

import numpy as np
import pandas as pd

from pdm.data.audit import COMPONENT_SENSOR, HOUR
from pdm.models.evaluation import HORIZON_HOURS, PERIODS, hours_to_failure, usable_rows

# The training months from this date on measure the scores. The fit stops 48 hours earlier, so that
# no failure is shared by the two groups.
MEASURED_FROM = pd.Timestamp("2015-07-01")

# "std" is the variation inside the window.
WINDOW_SETS = {
    "24 h": ["mean_24h"],
    "12 h": ["mean_12h"],
    "6 h": ["mean_6h"],
    "3 and 24 h": ["mean_3h", "mean_24h"],
    "3 and 12 h": ["mean_3h", "mean_12h"],
    "3 and 12 h, plus std 12 h": ["mean_3h", "mean_12h", "std_12h"],
    "3, 12 and 24 h": ["mean_3h", "mean_12h", "mean_24h"],
    "1, 3, 6, 12, 24 and 48 h": [f"mean_{hours}h" for hours in (1, 3, 6, 12, 24, 48)],
}

# Errors logged 24 hours before the failures of each component.
COMPONENT_ERRORS = {
    "comp1": ["error1"],
    "comp2": ["error2", "error3"],
    "comp3": ["error4"],
    "comp4": ["error5"],
}


def compare_windows(inputs: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Measure how well each set of windows separates the hours before a failure.

    Each figure is an AUC averaged over the four sensors: the chance that an hour before a failure
    scores above a normal hour. ``before_error`` keeps only the hours when no error is logged yet.
    """
    inputs, targets = _training_months(inputs), _training_months(targets)
    complete = inputs.groupby("machineID").cumcount() >= 47  # the longest window needs 48 readings
    rows = usable_rows(targets, "train") & complete
    normal = rows & ~(hours_to_failure(targets) <= HORIZON_HOURS)
    fitting = inputs["datetime"] < MEASURED_FROM - HORIZON_HOURS * HOUR
    measured = inputs["datetime"] >= MEASURED_FROM

    figures = []
    for component, sensor in COMPONENT_SENSOR.items():
        windows = _windows(inputs, sensor)
        wait = targets[f"hours_to_{component}"]
        faulty = rows & (wait <= HORIZON_HOURS)
        for name, columns in WINDOW_SETS.items():
            score = _linear_score(windows[columns], faulty & fitting, normal & fitting)
            reference = score[normal & measured]
            figures.append(
                {
                    "windows": name,
                    "all_48_hours": _auc(score[faulty & measured], reference),
                    "before_error": _auc(score[faulty & measured & (wait > 24)], reference),
                }
            )
    return pd.DataFrame(figures).groupby("windows", sort=False).mean()


def count_shifts(inputs: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Count the sustained shifts of each sensor that end with and without a failure.

    A shift is sustained while the 24-hour average is past three quarters of its usual level at the
    time of a failure. Shifts up to 6 hours apart are one. ``size`` is a multiple of that level.
    """
    inputs, targets = _training_months(inputs), _training_months(targets)
    machine = inputs["machineID"]
    settled = inputs["datetime"] <= PERIODS["train"][1] - HORIZON_HOURS * HOUR

    shifts = []
    for component, sensor in COMPONENT_SENSOR.items():
        distance = inputs[sensor] - inputs[sensor].mean()
        average = distance.groupby(machine).rolling(24).mean().droplevel("machineID")
        size = average / average[inputs[f"failed_{component}"]].mean()
        shifted = size > 0.75
        recent = shifted.groupby(machine).rolling(7, min_periods=1).sum().droplevel("machineID")
        error = inputs[COMPONENT_ERRORS[component]].any(axis=1).groupby(machine)
        nearby = error.rolling(49, center=True, min_periods=1).max().droplevel("machineID")
        hours = pd.DataFrame(
            {
                "shift": (shifted & (recent == 1)).cumsum(),
                "settled": settled,
                "fails": targets[f"hours_to_{component}"] <= HORIZON_HOURS,
                "matching_error": nearby,
                "size": size,
            }
        )[shifted]
        each = hours.groupby("shift").agg(
            settled=("settled", "first"),
            fails=("fails", "first"),
            matching_error=("matching_error", "first"),
            hours=("size", "count"),
            size=("size", "max"),
        )
        shifts.append(each[each["settled"]].assign(sensor=sensor))

    return (
        pd.concat(shifts)
        .groupby(["sensor", "fails"], sort=False)
        .agg(
            shifts=("hours", "count"),
            median_hours=("hours", "median"),
            median_size=("size", "median"),
            matching_error=("matching_error", "mean"),
        )
        .sort_index()
    )


def _training_months(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["datetime"] <= PERIODS["train"][1]]


def _windows(inputs: pd.DataFrame, sensor: str) -> pd.DataFrame:
    history = inputs.groupby("machineID")[sensor]
    windows = {f"mean_{hours}h": history.rolling(hours).mean() for hours in (1, 3, 6, 12, 24, 48)}
    windows["std_12h"] = history.rolling(12).std()
    return pd.DataFrame(windows).droplevel("machineID")


def _linear_score(windows: pd.DataFrame, faulty: pd.Series, normal: pd.Series) -> pd.Series:
    """Weigh the windows so that the two groups end up as far apart as possible (Fisher)."""
    spread = windows[faulty].cov() + windows[normal].cov()
    gap = windows[faulty].mean() - windows[normal].mean()
    return windows @ np.linalg.solve(spread, gap)


def _auc(faulty: pd.Series, normal: pd.Series) -> float:
    return np.searchsorted(np.sort(normal), faulty).mean() / len(normal)
