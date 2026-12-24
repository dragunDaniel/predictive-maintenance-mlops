"""Build the hourly input and target tables from the raw tables.

The row for an hour holds what was recorded up to that hour, and its targets only count failures
recorded after it. The reasons are in docs/adr/0001-hourly-inputs-and-targets.md.
"""

from collections.abc import Sequence

import pandas as pd

from pdm.data.audit import HOUR, KEY, has_repair
from pdm.data.schemas import RawDataError

Tables = dict[str, pd.DataFrame]

# Fixed lists: deriving them from the data would make the columns depend on future events.
ERROR_TYPES = ("error1", "error2", "error3", "error4", "error5")
COMPONENTS = ("comp1", "comp2", "comp3", "comp4")


def build_inputs(tables: Tables) -> pd.DataFrame:
    """Return one row per sensor reading with everything recorded up to that hour."""
    maint = tables["maint"]
    inputs = tables["telemetry"].sort_values("datetime")
    for component in COMPONENTS:
        replacements = maint[maint["comp"] == component]
        inputs = _match_event(inputs, replacements, f"last_replaced_{component}")

    inputs = inputs.sort_values(KEY, ignore_index=True)
    hours = pd.MultiIndex.from_frame(inputs[KEY])
    errors = _flag_events(hours, tables["errors"], "errorID", ERROR_TYPES)
    failures = _flag_events(hours, tables["failures"], "failure", COMPONENTS)
    inputs[list(ERROR_TYPES)] = errors.to_numpy()
    inputs[[f"failed_{component}" for component in COMPONENTS]] = failures.to_numpy()
    inputs = inputs.merge(tables["machines"], on="machineID", how="left", validate="many_to_one")

    incomplete = inputs.columns[inputs.isna().any()].tolist()
    if incomplete:
        raise RawDataError(f"Some readings have no value for {', '.join(incomplete)}")
    return inputs[[*KEY, *inputs.columns.difference(KEY, sort=False)]]


def build_targets(tables: Tables) -> pd.DataFrame:
    """Return, for each sensor reading, the hours until each component fails next.

    These columns describe the future, so they must never be used as model inputs. A missing value
    means that no later failure was recorded in the ``hours_observed`` hours that remain.
    """
    failures = tables["failures"]
    targets = tables["telemetry"][KEY].sort_values("datetime")
    for component in COMPONENTS:
        failed = failures[failures["failure"] == component]
        targets = _match_event(
            targets, failed, "next_failure", direction="forward", allow_exact_matches=False
        )
        wait = targets.pop("next_failure") - targets["datetime"]
        targets[f"hours_to_{component}"] = wait / HOUR
    targets["hours_observed"] = (targets["datetime"].max() - targets["datetime"]) // HOUR

    targets = targets.sort_values(KEY, ignore_index=True)
    hours = pd.MultiIndex.from_frame(targets[KEY])
    unrepaired = failures[~has_repair(failures, tables["maint"])]
    targets["failure_hour"] = hours.isin(pd.MultiIndex.from_frame(failures[KEY]))
    targets["unrepaired_failure"] = hours.isin(pd.MultiIndex.from_frame(unrepaired[KEY]))
    return targets


def _match_event(rows: pd.DataFrame, events: pd.DataFrame, name: str, **how) -> pd.DataFrame:
    """Add to each row the time of its machine's closest event, by default the last one so far."""
    events = events[KEY].sort_values("datetime")
    events[name] = events["datetime"]
    return pd.merge_asof(rows, events, on="datetime", by="machineID", **how)


def _flag_events(
    hours: pd.MultiIndex, events: pd.DataFrame, column: str, kinds: Sequence[str]
) -> pd.DataFrame:
    """Return one boolean column per kind of event and one row per hour in ``hours``."""
    unknown = sorted(set(events[column]) - set(kinds))
    if unknown:
        raise RawDataError(f"Unknown values in {column}: {', '.join(unknown)}")
    flags = events.assign(seen=True).pivot(index=KEY, columns=column, values="seen").notna()
    unmatched = len(flags.index.difference(hours))
    if unmatched:
        raise RawDataError(f"{unmatched} hours with a {column} have no sensor reading")
    return flags.reindex(index=hours, columns=list(kinds), fill_value=False)
