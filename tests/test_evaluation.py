"""Periods keep later records out, and alarms are scored as the protocol describes."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pdm.data.audit import HOUR, KEY
from pdm.data.etl import build_targets
from pdm.models.evaluation import (
    BACKTEST,
    HORIZON_HOURS,
    PERIODS,
    Score,
    hours_to_failure,
    score_alarms,
    usable_rows,
)


def test_periods_follow_each_other_and_cover_every_reading(targets):
    (first, train_end), (validation_start, validation_end), (test_start, last) = (
        PERIODS[name] for name in ("train", "validation", "test")
    )
    assert (first, last) == (targets["datetime"].min(), targets["datetime"].max())
    assert validation_start - train_end == HOUR
    assert test_start - validation_end == HOUR


def test_backtest_periods_follow_each_other_until_training_ends():
    starts, ends = zip(*(PERIODS[name] for name in BACKTEST), strict=True)
    assert [end + HOUR for end in ends[:-1]] == list(starts[1:])
    assert ends[-1] == PERIODS["train"][1]


@pytest.mark.parametrize(
    ("period", "failures"), [("train", 467), ("validation", 102), ("test", 104)]
)
def test_usable_rows_stop_48_hours_before_the_period_ends(targets, period, failures):
    first, last = PERIODS[period]
    usable = usable_rows(targets, period)
    hours = targets.loc[usable, "datetime"]
    assert (hours.min(), hours.max()) == (first, last - 48 * HOUR)
    assert not targets.loc[usable, "failure_hour"].any()
    assert score_alarms(targets, usable, period).failures == failures


@pytest.mark.parametrize("period", ["train", "validation"])
def test_labels_are_settled_before_the_next_period(known_at, targets, period):
    """Removing every later record changes neither the usable rows nor their labels."""

    def labels(table: pd.DataFrame) -> pd.DataFrame:
        rows = table[usable_rows(table, period)].reset_index(drop=True)
        return rows[KEY].assign(fails=hours_to_failure(rows) <= HORIZON_HOURS)

    assert_frame_equal(labels(build_targets(known_at(PERIODS[period][1]))), labels(targets))


@pytest.mark.parametrize(
    ("hours_before", "expected"),
    [
        pytest.param(range(1, 49), Score(102, 102, 0, 47), id="whole window"),
        pytest.param([48], Score(102, 102, 0, 47), id="first hour of the window"),
        pytest.param([1], Score(102, 102, 0, 0), id="too late to react"),
        pytest.param([49], Score(102, 0, 106, None), id="one hour too early"),
        pytest.param([], Score(102, 0, 0, None), id="no alarms"),
    ],
)
def test_alarms_at_a_known_distance_from_every_failure(targets, hours_before, expected):
    alarm = hours_to_failure(targets).isin(hours_before)
    assert score_alarms(targets, alarm, "validation") == expected


def test_an_alarm_that_names_another_component_is_false(targets):
    """Of the 20 failures of comp1, one comes together with a failure of comp4."""
    alarm = targets["hours_to_comp1"] <= HORIZON_HOURS
    assert score_alarms(targets, alarm, "validation", ["comp1"]) == Score(20, 20, 0, 47)
    assert score_alarms(targets, alarm, "validation", ["comp4"]) == Score(26, 1, 19, 47)


@pytest.mark.parametrize(("hours_apart", "false_alarms"), [(1, 30), (24, 30), (48, 30), (72, 20)])
def test_repeats_within_48_hours_are_one_false_alarm(targets, hours_apart, false_alarms):
    """Machine 6 never fails, so all its alarms are false. The period has 59 usable days."""
    hours = (targets["datetime"] - PERIODS["validation"][0]) // HOUR
    alarm = (targets["machineID"] == 6) & (hours % hours_apart == 0)
    assert score_alarms(targets, alarm, "validation") == Score(102, 0, false_alarms, None)


def test_alarms_that_do_not_match_the_rows_are_rejected(targets):
    predictions = usable_rows(targets, "validation")
    predictions = predictions[predictions].reset_index(drop=True)
    with pytest.raises(ValueError, match="one value per row"):
        score_alarms(targets, predictions, "validation")
