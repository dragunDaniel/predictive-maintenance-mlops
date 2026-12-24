"""The hourly tables lose no records, repeat no rows and never read the future."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from pdm.data.audit import HOUR, KEY
from pdm.data.etl import COMPONENTS, ERROR_TYPES, build_inputs, build_targets
from pdm.data.schemas import RawDataError

HOURS_TO = [f"hours_to_{component}" for component in COMPONENTS]


@pytest.fixture(scope="module")
def inputs(tables) -> pd.DataFrame:
    return build_inputs(tables)


@pytest.fixture(scope="module")
def targets(tables) -> pd.DataFrame:
    return build_targets(tables)


def known_at(tables: dict[str, pd.DataFrame], moment: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Return the raw tables without anything stamped after ``moment``."""
    return {
        name: table[table["datetime"] <= moment] if "datetime" in table else table
        for name, table in tables.items()
    }


def keys(table: pd.DataFrame, selected: pd.Series) -> pd.DataFrame:
    return table.loc[selected, KEY].sort_values(KEY, ignore_index=True)


def test_both_tables_have_exactly_one_row_per_reading(tables, inputs, targets):
    readings = tables["telemetry"][KEY].sort_values(KEY, ignore_index=True)
    assert_frame_equal(inputs[KEY], readings)
    assert_frame_equal(targets[KEY], readings)


def test_every_event_lands_in_its_own_hour(tables, inputs):
    errors, failures, maint = tables["errors"], tables["failures"], tables["maint"]
    for error in ERROR_TYPES:
        assert_frame_equal(keys(inputs, inputs[error]), keys(errors, errors["errorID"] == error))
    during_telemetry = maint["datetime"] >= inputs["datetime"].min()
    for component in COMPONENTS:
        failed = inputs[f"failed_{component}"]
        assert_frame_equal(keys(inputs, failed), keys(failures, failures["failure"] == component))
        replaced = inputs[f"last_replaced_{component}"] == inputs["datetime"]
        logged = during_telemetry & (maint["comp"] == component)
        assert_frame_equal(keys(inputs, replaced), keys(maint, logged))


@pytest.mark.parametrize(
    "moment",
    [
        pytest.param("2015-01-02 02:00", id="hour before the unrepaired failures"),
        pytest.param("2015-01-04 05:00", id="hour before an error of machine 1"),
        pytest.param("2015-01-05 05:00", id="hour before a failure and repair of machine 1"),
        pytest.param("2015-07-01 00:00", id="middle of the year"),
        pytest.param("2015-12-31 05:00", id="hour before the last failures"),
    ],
)
def test_inputs_do_not_change_when_the_future_is_removed(tables, inputs, moment):
    moment = pd.Timestamp(moment)
    past = inputs[inputs["datetime"] <= moment].reset_index(drop=True)
    assert_frame_equal(build_inputs(known_at(tables, moment)), past, check_exact=True)


def test_targets_do_not_claim_outcomes_after_the_last_record(tables, targets):
    moment = pd.Timestamp("2015-07-01 00:00")
    past = targets[targets["datetime"] <= moment].reset_index(drop=True)
    past["hours_observed"] = (moment - past["datetime"]) // HOUR
    past[HOURS_TO] = past[HOURS_TO].where(past[HOURS_TO].le(past["hours_observed"], axis=0))
    assert_frame_equal(build_targets(known_at(tables, moment)), past)


@pytest.mark.parametrize(
    "machine",
    [
        pytest.param(6, id="never fails"),
        pytest.param(16, id="two unrepaired failures at once"),
        pytest.param(99, id="most failures"),
    ],
)
def test_times_match_a_direct_calculation(tables, inputs, targets, machine):
    rows = inputs[inputs["machineID"] == machine].merge(targets, on=KEY)
    maint = tables["maint"].query("machineID == @machine")
    failures = tables["failures"].query("machineID == @machine")
    for component in COMPONENTS:
        replaced = maint.loc[maint["comp"] == component, "datetime"].tolist()
        failed = failures.loc[failures["failure"] == component, "datetime"].tolist()
        last_replaced = [max(t for t in replaced if t <= hour) for hour in rows["datetime"]]
        hours_to = [
            min(((t - hour) / HOUR for t in failed if t > hour), default=float("nan"))
            for hour in rows["datetime"]
        ]
        assert rows[f"last_replaced_{component}"].tolist() == last_replaced
        assert_series_equal(rows[f"hours_to_{component}"], pd.Series(hours_to), check_names=False)


def test_interval_boundaries_around_a_failure(inputs, targets):
    """Machine 1 logs error5 exactly 24 hours before comp4 fails and is replaced."""
    failure = pd.Timestamp("2015-01-05 06:00")
    rows = inputs[inputs["machineID"] == 1].merge(targets, on=KEY).set_index("datetime")
    before = rows.loc[[failure - 25 * HOUR, failure - 24 * HOUR, failure - HOUR]]
    assert before["hours_to_comp4"].tolist() == [25, 24, 1]
    assert before["error5"].tolist() == [False, True, False]
    assert not before["failed_comp4"].any()
    assert (before["last_replaced_comp4"] < before.index.min()).all()

    during = rows.loc[failure]
    assert during["failed_comp4"]
    assert during["failure_hour"]
    assert during["last_replaced_comp4"] == failure
    assert during["hours_to_comp4"] > 24


def test_rows_that_need_care_are_marked(inputs, targets):
    unrepaired = [
        inputs[f"failed_{component}"] & (inputs[f"last_replaced_{component}"] != inputs["datetime"])
        for component in COMPONENTS
    ]
    assert sum(marks.sum() for marks in unrepaired) == 18
    assert targets["unrepaired_failure"].equals(pd.concat(unrepaired, axis=1).any(axis=1))
    assert targets["unrepaired_failure"].sum() == 17
    assert targets["failure_hour"].sum() == 719
    assert (targets["hours_observed"] < 24).sum() == 2400
    assert (targets[HOURS_TO].min(axis=1) <= 24).sum() == 17184


@pytest.mark.parametrize(
    ("table", "damage", "message"),
    [
        ("errors", lambda t: t.replace("error5", "error9"), "Unknown values in errorID: error9"),
        ("telemetry", lambda t: t[t["machineID"] != 1], "have no sensor reading"),
        ("machines", lambda t: t[t["machineID"] != 1], "no value for model, age"),
    ],
)
def test_inconsistent_raw_tables_are_rejected(tables, table, damage, message):
    with pytest.raises(RawDataError, match=message):
        build_inputs({**tables, table: damage(tables[table])})
