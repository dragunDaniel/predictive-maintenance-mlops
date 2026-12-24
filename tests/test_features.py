"""Windows use only past and complete readings of one machine, and hide the visit calendar."""

import pandas as pd
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from pdm.data.audit import HOUR, KEY
from pdm.data.etl import ERROR_TYPES, build_inputs
from pdm.features.windows import SENSORS, build_features


@pytest.fixture(scope="module")
def features(inputs) -> pd.DataFrame:
    return build_features(inputs)


def test_features_follow_the_rows_of_the_inputs(inputs, features):
    assert_frame_equal(features[KEY], inputs[KEY])


def test_nothing_that_reveals_the_calendar_is_offered(features):
    """Replacements, failures and the hour of the day are left out on purpose (ADR 0002)."""
    assert features.columns.tolist() == [
        *("machineID", "datetime"),
        *("volt_mean_3h", "rotate_mean_3h", "pressure_mean_3h", "vibration_mean_3h"),
        *("volt_mean_12h", "rotate_mean_12h", "pressure_mean_12h", "vibration_mean_12h"),
        *("error1_count_24h", "error2_count_24h", "error3_count_24h"),
        *("error4_count_24h", "error5_count_24h"),
        *("model", "age"),
    ]


@pytest.mark.parametrize(
    "moment",
    [
        pytest.param("2015-01-02 05:00", id="first complete windows"),
        pytest.param("2015-01-04 05:00", id="hour before an error of machine 1"),
        pytest.param("2015-07-01 00:00", id="middle of the year"),
    ],
)
def test_features_do_not_change_when_the_future_is_removed(known_at, features, moment):
    moment = pd.Timestamp(moment)
    past = features[features["datetime"] <= moment].reset_index(drop=True)
    rebuilt = build_features(build_inputs(known_at(moment)))
    assert_frame_equal(rebuilt, past, check_exact=True)


@pytest.mark.parametrize("machine", [1, 50, 100])
def test_windows_match_a_direct_calculation(inputs, features, machine):
    source = inputs[inputs["machineID"] == machine]
    result = features[features["machineID"] == machine]
    for sensor in SENSORS:
        for hours in (3, 12):
            direct = sliding_window_view(source[sensor], hours).mean(axis=1)
            assert_allclose(result[f"{sensor}_mean_{hours}h"][hours - 1 :], direct, rtol=1e-12)
    for error in ERROR_TYPES:
        direct = sliding_window_view(source[error], 24).sum(axis=1)
        assert result[f"{error}_count_24h"][23:].tolist() == direct.tolist()


def test_only_incomplete_windows_are_missing(features):
    """A value in the first hours of a machine would come from the machine before it."""
    hours_so_far = features.groupby("machineID").cumcount() + 1
    for column in features.columns.drop(KEY):
        needed = {"3h": 3, "12h": 12, "24h": 24}.get(column.split("_")[-1], 1)
        assert features[column].isna().equals(hours_so_far < needed), column


def test_an_error_counts_until_the_hour_before_its_failure(features):
    """Machine 1 logs error5 exactly 24 hours before comp4 fails."""
    failure = pd.Timestamp("2015-01-05 06:00")
    count = features[features["machineID"] == 1].set_index("datetime")["error5_count_24h"]
    assert count[failure - 25 * HOUR] == 0
    assert (count[failure - 24 * HOUR : failure - HOUR] == 1).all()
    assert count[failure] == 0
