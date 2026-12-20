"""Cleaning must be causal, keep unknown labels unknown, and not invent missing rows."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import LIMITS, SENSORS, clean, load_raw  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def cleaned(raw):
    return clean(raw)


def test_regular_timestamps_and_physical_limits(cleaned):
    data = cleaned[0]
    assert len(data) == 52416 and data.index.is_unique
    observed = data.loc[~data["is_gap"], SENSORS]
    assert observed.notna().all().all()
    for sensor, (low, high) in LIMITS.items():
        assert observed[sensor].between(low, high).all(), sensor


def test_gaps_stay_empty_and_fault_is_not_assumed_normal(cleaned):
    data = cleaned[0]
    gaps = data[data["is_gap"]]
    assert len(gaps) == 240
    assert gaps[SENSORS].isna().all().all() and gaps["Fault"].isna().all()


def test_future_rows_do_not_change_earlier_cleaned_values(raw, cleaned):
    data, _, params = cleaned
    cut = pd.Timestamp("2027-02-01")
    altered = raw.copy()
    later = altered["Timestamp"] >= cut
    altered.loc[later, SENSORS] = altered.loc[later, SENSORS] * 3 + 7
    changed = clean(altered, params)[0]
    pd.testing.assert_frame_equal(data[data.index < cut], changed[changed.index < cut])


def test_parameters_are_fitted_on_training_rows_only(raw, cleaned):
    altered = raw.copy()
    later = altered["Timestamp"] >= "2026-11-25"
    altered.loc[later, SENSORS] = altered.loc[later, SENSORS] * 2
    _, _, params = clean(altered)
    assert params["spike_scale"] == pytest.approx(cleaned[2]["spike_scale"])
    pd.testing.assert_frame_equal(params["month_hour_median"], cleaned[2]["month_hour_median"])
