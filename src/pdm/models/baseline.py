"""Rules that raise alarms without a model. They set the bar that a model has to beat.

The reasons are in docs/adr/0002-evaluation-protocol.md.
"""

import pandas as pd

from pdm.data.audit import HOUR, VISIT_CYCLE
from pdm.data.etl import COMPONENTS, ERROR_TYPES


def baseline_alarms(inputs: pd.DataFrame) -> pd.DataFrame:
    """Return one boolean column per rule, true in the hours when that rule raises an alarm.

    Visits repeat every 15 days, so the last replacement gives the dates of the next ones. The
    replacements logged in 2014 do not follow that calendar, so each machine needs a visit first.
    """
    error = inputs[list(ERROR_TYPES)].any(axis=1)
    last_visit = inputs[[f"last_replaced_{component}" for component in COMPONENTS]].max(axis=1)

    def visit_in(hours: int) -> pd.Series:
        return (inputs["datetime"] + hours * HOUR - last_visit) % VISIT_CYCLE == pd.Timedelta(0)

    return pd.DataFrame(
        {"error": error, "error + calendar": error & visit_in(24), "calendar": visit_in(48)}
    )
