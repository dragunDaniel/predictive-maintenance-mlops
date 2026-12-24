"""The audit finds the problems it looks for, and its key figures stay correct.

The raw files have no structural problems, so each check is proven on real rows damaged on purpose.
"""

import pandas as pd
import pytest

from pdm.data.audit import count_missing_readings, count_problems, measure
from pdm.data.schemas import RAW_SCHEMAS, load_raw_table

PRIMARY_KEY = RAW_SCHEMAS["telemetry"].primary_key
MACHINE_IDS = pd.Series([1, 2])
ROW = 5


@pytest.fixture(scope="module")
def tables(raw_dir) -> dict[str, pd.DataFrame]:
    return {name: load_raw_table(raw_dir, name) for name in RAW_SCHEMAS}


@pytest.fixture
def readings(tables) -> pd.DataFrame:
    """Real readings of two machines."""
    telemetry = tables["telemetry"]
    return telemetry[telemetry["machineID"].isin(MACHINE_IDS)].reset_index(drop=True)


def _replace(frame: pd.DataFrame, column: str, value: object) -> pd.DataFrame:
    damaged = frame.copy()
    damaged.loc[ROW, column] = value
    return damaged


def test_intact_readings_have_no_problems(readings):
    assert set(count_problems(readings, PRIMARY_KEY, MACHINE_IDS).values()) == {0}
    assert count_missing_readings(readings, MACHINE_IDS) == 0


@pytest.mark.parametrize(
    ("problem", "damage"),
    [
        ("Null values", lambda f: _replace(f, "volt", None)),
        ("Exact duplicate rows", lambda f: pd.concat([f, f.loc[[ROW]]])),
        ("Repeated keys", lambda f: pd.concat([f, f.loc[[ROW]].assign(volt=0.0)])),
        ("Unknown machines", lambda f: _replace(f, "machineID", 999)),
        (
            "Timestamps off the hour",
            lambda f: _replace(f, "datetime", f.loc[ROW, "datetime"] + pd.Timedelta(minutes=1)),
        ),
    ],
)
def test_each_problem_is_detected(readings, problem, damage):
    assert count_problems(damage(readings), PRIMARY_KEY, MACHINE_IDS)[problem] == 1


def test_missing_reading_is_detected(readings):
    assert count_missing_readings(readings.drop(index=ROW), MACHINE_IDS) == 1


def test_key_figures_of_the_pinned_dataset(tables):
    found = measure(tables)
    assert found.missing_readings == 0
    assert found.failure_events == 719
    assert len(found.unrepaired) == 18
    assert found.repaired_after_error == found.repaired_events == 702
    assert (found.visits, found.visits_with_failure) == (2163, 702)
    assert (found.calendar_alarms, found.calendar_hits) == (709, 702)
    assert found.extra_join_rows == {"errors": 303, "maint": 723, "failures": 42}
    assert found.readings_before_failure == 17184
    assert found.readings_without_outcome == 2400
