"""Measurements behind the raw data audit. Nothing here writes to the raw files."""

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

KEY = ["machineID", "datetime"]
HOUR = pd.Timedelta(hours=1)
HORIZON = pd.Timedelta(hours=24)
VISIT_CYCLE = pd.Timedelta(days=15)

# Each component disturbs a single sensor before it fails. sensor_deviation() measures it.
COMPONENT_SENSOR = {"comp1": "volt", "comp2": "rotate", "comp3": "pressure", "comp4": "vibration"}


def count_problems(
    frame: pd.DataFrame, primary_key: Iterable[str], machine_ids: pd.Series
) -> dict[str, int]:
    """Count the basic integrity problems of one table."""
    problems = {
        "Null values": frame.isna().sum().sum(),
        "Exact duplicate rows": frame.duplicated().sum(),
        "Repeated keys": frame.duplicated(list(primary_key)).sum(),
        "Unknown machines": (~frame["machineID"].isin(machine_ids)).sum(),
    }
    if "datetime" in frame:
        stamps = frame["datetime"]
        problems["Timestamps off the hour"] = (stamps != stamps.dt.floor("h")).sum()
    return {name: int(count) for name, count in problems.items()}


def count_missing_readings(telemetry: pd.DataFrame, machine_ids: pd.Series) -> int:
    """Count machine-hours without a reading between the first and the last timestamp."""
    hours = (telemetry["datetime"].max() - telemetry["datetime"].min()) // HOUR + 1
    return hours * len(machine_ids) - len(machine_hours(telemetry))


def machine_hours(events: pd.DataFrame) -> pd.DataFrame:
    """Return the distinct machine and hour pairs in which something was recorded."""
    return events[KEY].drop_duplicates()


def has_repair(failures: pd.DataFrame, maint: pd.DataFrame) -> pd.Series:
    """Tell which failures have that component replaced on the same machine and hour."""
    repairs = pd.MultiIndex.from_frame(maint[[*KEY, "comp"]])
    failed = pd.MultiIndex.from_frame(failures[[*KEY, "failure"]])
    return pd.Series(failed.isin(repairs), index=failures.index)


def count_extra_join_rows(telemetry: pd.DataFrame, events: pd.DataFrame) -> int:
    """Count the readings that a plain left join of ``events`` would duplicate."""
    return len(telemetry[KEY].merge(events, on=KEY, how="left")) - len(telemetry)


def count_readings_before_failure(telemetry: pd.DataFrame, failures: pd.DataFrame) -> int:
    """Count readings whose machine fails within the next 24 hours, failure hour excluded."""
    failure_hours = machine_hours(failures).assign(failed_at=lambda f: f["datetime"])
    upcoming = pd.merge_asof(
        telemetry[KEY].sort_values("datetime"),
        failure_hours.sort_values("datetime"),
        on="datetime",
        by="machineID",
        direction="forward",
        allow_exact_matches=False,
    )
    return int((upcoming["failed_at"] - upcoming["datetime"] <= HORIZON).sum())


def cycle_position(events: pd.DataFrame, origin: pd.Timestamp) -> pd.Series:
    """Locate each event within the repeating 15-day cycle that starts at ``origin``."""
    return (events["datetime"] - origin) % VISIT_CYCLE


def predict_with_calendar(
    errors: pd.DataFrame, visits: pd.DataFrame, origin: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Predict failures with neither sensors nor a model.

    A failure is predicted 24 hours after an error if that hour is on the machine's visit calendar.
    """
    calendar = cycle_position(visits, origin).groupby(visits["machineID"]).first()
    predicted = machine_hours(errors)
    predicted = predicted.assign(datetime=predicted["datetime"] + HORIZON)
    on_calendar = cycle_position(predicted, origin) == predicted["machineID"].map(calendar)
    return predicted[on_calendar & (predicted["datetime"] <= end)]


def sensor_deviation(
    telemetry: pd.DataFrame, failures: pd.DataFrame, offsets: Iterable[int]
) -> pd.DataFrame:
    """Average how far each component's sensor is from normal at given hours from its failure.

    Rows are hour offsets, columns are components, and values are standard deviations from the
    sensor's mean. Hours with several failed components are left out because their effects mix.
    """
    single = failures[~failures.duplicated(KEY, keep=False)]
    expected = single.merge(pd.DataFrame({"offset": list(offsets)}), how="cross")
    expected["datetime"] += expected["offset"] * HOUR
    readings = expected.merge(telemetry, on=KEY)
    deviation = {}
    for component, sensor in COMPONENT_SENSOR.items():
        values = readings[readings["failure"] == component].groupby("offset")[sensor].mean()
        deviation[component] = (values - telemetry[sensor].mean()) / telemetry[sensor].std()
    return pd.DataFrame(deviation)


@dataclass(frozen=True)
class Findings:
    """Facts about how the tables relate to each other over time."""

    start: pd.Timestamp
    end: pd.Timestamp
    missing_readings: int
    failure_events: int
    failing_machines: int
    readings_before_failure: int
    readings_without_outcome: int
    unrepaired: pd.DataFrame
    unrepaired_deviation: pd.DataFrame
    repaired_events: int
    repaired_after_error: int
    repaired_deviation: pd.DataFrame
    earlier_replacements: pd.DataFrame
    visits: int
    visit_times: list[str]
    visits_with_failure: int
    cycle_days_per_machine: int
    calendar_alarms: int
    calendar_hits: int
    extra_join_rows: dict[str, int]


def measure(tables: dict[str, pd.DataFrame]) -> Findings:
    """Measure how the five raw tables relate to each other over time."""
    telemetry, errors, maint = tables["telemetry"], tables["errors"], tables["maint"]
    failures, machine_ids = tables["failures"], tables["machines"]["machineID"]
    start, end = telemetry["datetime"].min(), telemetry["datetime"].max()

    failure_hours = machine_hours(failures)
    repaired = has_repair(failures, maint)
    repaired_hours = machine_hours(failures[repaired])
    day_before = repaired_hours.assign(datetime=repaired_hours["datetime"] - HORIZON)
    during_telemetry = maint["datetime"] >= start
    visits = machine_hours(maint[during_telemetry])
    positions = cycle_position(visits, start).groupby(visits["machineID"]).nunique()
    alarms = predict_with_calendar(errors, visits, start, end)

    return Findings(
        start=start,
        end=end,
        missing_readings=count_missing_readings(telemetry, machine_ids),
        failure_events=len(failure_hours),
        failing_machines=failures["machineID"].nunique(),
        readings_before_failure=count_readings_before_failure(telemetry, failures),
        readings_without_outcome=int((telemetry["datetime"] > end - HORIZON).sum()),
        unrepaired=failures[~repaired],
        unrepaired_deviation=sensor_deviation(telemetry, failures[~repaired], range(-20, 25)),
        repaired_events=len(repaired_hours),
        repaired_after_error=len(day_before.merge(machine_hours(errors), on=KEY)),
        repaired_deviation=sensor_deviation(telemetry, failures[repaired], (-49, -48, 0, 1)),
        earlier_replacements=maint[~during_telemetry],
        visits=len(visits),
        visit_times=sorted(visits["datetime"].dt.strftime("%H:%M").unique()),
        visits_with_failure=len(visits.merge(failure_hours, on=KEY)),
        cycle_days_per_machine=int(positions.max()),
        calendar_alarms=len(alarms),
        calendar_hits=len(alarms.merge(failure_hours, on=KEY)),
        extra_join_rows={
            name: count_extra_join_rows(telemetry, tables[name])
            for name in ("errors", "maint", "failures")
        },
    )
