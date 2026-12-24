"""Choose the rows of each period and score alarms against the failures that followed.

The reasons are in docs/adr/0002-evaluation-protocol.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from pdm.data.audit import HOUR, KEY
from pdm.data.etl import COMPONENTS

HORIZON_HOURS = 48

# First and last hour of each period. The test period is kept for the final comparison.
PERIODS = {
    "train": (pd.Timestamp("2015-01-01 06:00"), pd.Timestamp("2015-08-31 23:00")),
    "validation": (pd.Timestamp("2015-09-01 00:00"), pd.Timestamp("2015-10-31 23:00")),
    "test": (pd.Timestamp("2015-11-01 00:00"), pd.Timestamp("2016-01-01 06:00")),
    "March-April": (pd.Timestamp("2015-03-01 00:00"), pd.Timestamp("2015-04-30 23:00")),
    "May-June": (pd.Timestamp("2015-05-01 00:00"), pd.Timestamp("2015-06-30 23:00")),
    "July-August": (pd.Timestamp("2015-07-01 00:00"), pd.Timestamp("2015-08-31 23:00")),
}

# Training months that also score a model, if it was fitted only on the months before them.
BACKTEST = ("March-April", "May-June", "July-August")


@dataclass(frozen=True)
class Score:
    """Result of the alarms raised in one period."""

    failures: int
    detected: int
    false_alarms: int
    median_notice: float | None  # hours, or None if no failure was detected


def hours_to_failure(targets: pd.DataFrame, components: Sequence[str] = COMPONENTS) -> pd.Series:
    """Return the hours until any of the components fails next."""
    return targets[[f"hours_to_{component}" for component in components]].min(axis=1)


def usable_rows(targets: pd.DataFrame, period: str) -> pd.Series:
    """Mark the rows of a period whose next 48 hours also belong to it, except failure hours."""
    first, last = PERIODS[period]
    complete = targets["datetime"].between(first, last - HORIZON_HOURS * HOUR)
    return complete & ~targets["failure_hour"]


def score_alarms(
    targets: pd.DataFrame, alarm: pd.Series, period: str, components: Sequence[str] = COMPONENTS
) -> Score:
    """Score an alarm signal that has one boolean per row of ``targets``.

    A failure counts only if the 48 hours before it are usable rows of the period. Failures of any
    other component are ignored, so an alarm followed only by one of those is false.
    """
    if not alarm.index.equals(targets.index):
        raise ValueError("alarm needs one value per row of targets, in the same order")
    first, last = PERIODS[period]
    horizon = HORIZON_HOURS * HOUR
    wait = hours_to_failure(targets, components)
    failures = targets.loc[wait == 1, KEY].assign(datetime=lambda hour: hour["datetime"] + HOUR)
    counted = failures["datetime"].between(first + horizon, last - horizon + HOUR)
    failures = pd.MultiIndex.from_frame(failures[counted])

    rows = targets[usable_rows(targets, period) & alarm]
    wait = wait[rows.index]
    useful = wait <= HORIZON_HOURS
    # A row is known one hour after its stamp, so the notice is one hour shorter than the wait.
    warnings = pd.DataFrame(
        {
            "machineID": rows["machineID"],
            "datetime": rows["datetime"] + wait * HOUR,
            "notice": wait - 1,
        }
    )
    notice = warnings[useful].groupby(KEY)["notice"].max()
    notice = notice[notice.index.isin(failures)]
    return Score(
        failures=len(failures),
        detected=len(notice),
        false_alarms=_count_alarms(rows[~useful]),
        median_notice=float(notice.median()) if len(notice) else None,
    )


def _count_alarms(rows: pd.DataFrame) -> int:
    """Count alarms, taking the repeats on a machine during the next 48 hours as the same one."""
    count, open_until = 0, {}
    for machine, hour in rows[KEY].sort_values("datetime").itertuples(index=False):
        if machine not in open_until or hour >= open_until[machine]:
            open_until[machine] = hour + HORIZON_HOURS * HOUR
            count += 1
    return count
