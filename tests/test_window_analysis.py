"""The analysis gives the figures cited in ADR 0003 and takes them from the training months only."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pdm.data.etl import build_inputs, build_targets
from pdm.features.analysis import compare_windows, count_shifts
from pdm.models.evaluation import PERIODS


@pytest.fixture(scope="module")
def windows(inputs, targets) -> pd.DataFrame:
    return compare_windows(inputs, targets)


@pytest.fixture(scope="module")
def shifts(inputs, targets) -> pd.DataFrame:
    return count_shifts(inputs, targets)


def test_window_figures_match_the_adr(windows):
    assert {name: tuple(figures) for name, figures in windows.round(3).iterrows()} == {
        "24 h": (0.956, 0.922),
        "12 h": (0.968, 0.948),
        "6 h": (0.972, 0.961),
        "3 and 24 h": (0.975, 0.960),
        "3 and 12 h": (0.976, 0.964),
        "3 and 12 h, plus std 12 h": (0.976, 0.965),
        "3, 12 and 24 h": (0.976, 0.963),
        "1, 3, 6, 12, 24 and 48 h": (0.977, 0.965),
    }


def test_shift_figures_match_the_adr(shifts):
    count = shifts["shifts"]
    with_error = (shifts["matching_error"] * count).round()
    assert count.groupby("fails").sum().to_dict() == {False: 1314, True: 503}
    assert with_error.groupby("fails").sum().to_dict() == {False: 44, True: 503}


def test_harmless_shifts_are_as_large_and_as_long_as_real_ones(shifts):
    look = shifts[["median_hours", "median_size"]]
    ratio = look.xs(True, level="fails") / look.xs(False, level="fails")
    assert ratio.stack().between(0.95, 1.05).all()


def test_later_months_change_nothing(known_at, windows, shifts):
    raw = known_at(PERIODS["train"][1])
    training = build_inputs(raw), build_targets(raw)
    assert_frame_equal(compare_windows(*training), windows, check_exact=True)
    assert_frame_equal(count_shifts(*training), shifts, check_exact=True)
