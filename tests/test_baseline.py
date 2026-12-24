"""The rules give the documented scores and use only what was known at each hour."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pdm.data.audit import measure
from pdm.models.baseline import baseline_alarms
from pdm.models.evaluation import PERIODS, Score, score_alarms


def test_baseline_scores(inputs, targets):
    alarms = baseline_alarms(inputs)
    scores = {rule: score_alarms(targets, alarms[rule], "validation") for rule in alarms}
    assert scores == {
        "error": Score(102, 102, 412, 23),
        "error + calendar": Score(102, 102, 1, 23),
        "calendar": Score(102, 102, 283, 47),
    }


@pytest.mark.parametrize(
    "moment",
    [
        pytest.param("2015-01-08 05:00", id="many machines without a visit yet"),
        pytest.param("2015-09-15 05:00", id="validation"),
    ],
)
def test_rules_ignore_later_rows(inputs, moment):
    past = inputs[inputs["datetime"] <= pd.Timestamp(moment)]
    assert_frame_equal(baseline_alarms(past), baseline_alarms(inputs).loc[past.index])


def test_rules_and_horizon_rest_on_facts_seen_in_the_training_months(known_at):
    found = measure(known_at(PERIODS["train"][1]))
    assert found.repaired_after_error == found.repaired_events == 476
    assert found.cycle_days_per_machine == 1
    deviation = found.repaired_deviation.abs()
    assert (deviation.loc[-49] < 0.25).all()
    assert (deviation.loc[-48] > 1).all()
