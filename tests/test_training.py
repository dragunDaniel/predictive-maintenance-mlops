"""The main model learns only from the past and gives the figures cited in ADR 0004."""

import pandas as pd
import pytest
import sklearn
from numpy.testing import assert_array_equal
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.multioutput import MultiOutputClassifier
from sklearn.tree import DecisionTreeClassifier

from pdm.data.audit import HOUR
from pdm.data.etl import COMPONENTS, build_inputs, build_targets
from pdm.features.windows import build_features
from pdm.models.evaluation import BACKTEST, PERIODS, Score, score_alarms
from pdm.models.training import (
    SIGNALS,
    failure_probability,
    fit_model,
    load_model,
    model_alarms,
    save_model,
)


@pytest.fixture(scope="module")
def models(features, targets) -> dict[str, MultiOutputClassifier]:
    """One model for each scored period, fitted on the months before it."""
    return {
        period: fit_model(features, targets, cutoff=PERIODS[period][0])
        for period in (*BACKTEST, "validation")
    }


@pytest.fixture(scope="module")
def alarms(models, features) -> pd.DataFrame:
    """Alarms of the model fitted on every training month."""
    return model_alarms(models["validation"], features)


def test_model_scores(models, features, targets):
    scores = {
        period: score_alarms(targets, model_alarms(model, features).any(axis=1), period)
        for period, model in models.items()
    }
    assert scores == {
        "March-April": Score(113, 113, 14, 23),
        "May-June": Score(104, 104, 18, 23),
        "July-August": Score(107, 107, 34, 23),
        "validation": Score(102, 102, 19, 23),
    }


def test_alarms_name_the_component_that_fails(alarms, targets):
    scores = {c: score_alarms(targets, alarms[c], "validation", [c]) for c in COMPONENTS}
    assert scores == {
        "comp1": Score(20, 20, 5, 23),
        "comp2": Score(41, 41, 5, 23),
        "comp3": Score(19, 19, 8, 23),
        "comp4": Score(26, 26, 1, 23),
    }


def test_each_tree_is_the_rule_in_the_adr(models, alarms, features):
    """One leaf raises the alarm, after an error and a shift in the sensor that goes with it."""
    rules = {}
    for component, tree in zip(COMPONENTS, models["validation"].estimators_, strict=True):
        alarmed = features.loc[alarms[component], SIGNALS]
        assert len(set(tree.apply(alarmed))) == 1
        *quiet, alarm = sorted(tree.tree_.value[tree.tree_.children_left == -1, 0, 1])
        assert alarm > 0.88 and max(quiet) < 0.16
        splits = tree.decision_path(alarmed.head(1)).indices[:-1]
        rules[component] = {
            SIGNALS[tree.tree_.feature[node]]: round(tree.tree_.threshold[node], 1)
            for node in splits
        }
    assert rules == {
        "comp1": {"error1_count_24h": 0.5, "volt_mean_12h": 183.1},
        "comp2": {"error2_count_24h": 0.5, "rotate_mean_12h": 403.1},
        "comp3": {"error4_count_24h": 0.5, "pressure_mean_3h": 117.0},
        "comp4": {"error5_count_24h": 0.5, "vibration_mean_12h": 45.1},
    }


def test_fit_ignores_everything_after_the_cutoff(known_at, models):
    cutoff = PERIODS["March-April"][0]
    raw = known_at(cutoff - HOUR)
    rebuilt = fit_model(build_features(build_inputs(raw)), build_targets(raw), cutoff)
    for tree, expected in zip(rebuilt.estimators_, models["March-April"].estimators_, strict=True):
        for part in ("feature", "threshold", "value", "n_node_samples"):
            assert_array_equal(getattr(tree.tree_, part), getattr(expected.tree_, part))


def test_rows_used_to_fit(models, targets):
    """Every hour from the first complete window to 48 hours before the cutoff, except failures."""
    last = PERIODS["validation"][0] - 49 * HOUR
    hours = targets[targets["datetime"].between(pd.Timestamp("2015-01-02 05:00"), last)]
    used = {tree.tree_.n_node_samples[0] for tree in models["validation"].estimators_}
    assert used == {len(hours) - hours["failure_hour"].sum()}


def test_incomplete_windows_raise_no_alarm(alarms, features):
    incomplete = features[SIGNALS].isna().any(axis=1)
    assert incomplete.sum() == 2300
    assert not alarms[incomplete].to_numpy().any()


def test_another_classifier_can_be_fitted(features, targets):
    stump = DecisionTreeClassifier(max_depth=1)
    model = fit_model(features, targets, PERIODS["March-April"][0], stump)
    assert [tree.get_depth() for tree in model.estimators_] == [1, 1, 1, 1]


def test_tables_with_different_rows_are_rejected(features, targets):
    with pytest.raises(ValueError, match="same rows"):
        fit_model(features, targets[::-1], cutoff=PERIODS["March-April"][0])


def test_probability_is_the_share_of_training_hours_before_a_failure(models, features, targets):
    rows = (
        (targets["datetime"] < PERIODS["validation"][0] - 48 * HOUR)
        & ~targets["failure_hour"]
        & features[SIGNALS].notna().all(axis=1)
    )
    probability = failure_probability(models["validation"], features[rows])
    for component in COMPONENTS:
        fails_soon = targets.loc[rows, f"hours_to_{component}"] <= 48
        share = fails_soon.groupby(probability[component]).mean()
        assert share.tolist() == pytest.approx(share.index.tolist())


def test_alarm_means_more_likely_than_not(models, alarms, features):
    complete = features[SIGNALS].notna().all(axis=1)
    probability = failure_probability(models["validation"], features[complete])
    assert (probability > 0.5).equals(alarms[complete])


def test_saved_model_gives_the_same_answers(models, features, tmp_path):
    path = tmp_path / "models" / "model.pkl"
    save_model(models["validation"], path)
    complete = features[features[SIGNALS].notna().all(axis=1)]
    expected = failure_probability(models["validation"], complete)
    assert failure_probability(load_model(path), complete).equals(expected)


def test_model_saved_with_another_version_is_refused(models, tmp_path):
    path = tmp_path / "model.pkl"
    save_model(models["validation"], path)
    version = sklearn.__version__.encode()
    path.write_bytes(path.read_bytes().replace(version, b"0" * len(version)))
    with pytest.raises(InconsistentVersionWarning):
        load_model(path)
