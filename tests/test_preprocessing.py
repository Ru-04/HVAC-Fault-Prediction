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
    for name in ["frozen_remove_run", "spike_flag_at", "spike_remove_at"]:
        assert params[name] == pytest.approx(cleaned[2][name]), name
    pd.testing.assert_frame_equal(params["month_hour_median"], cleaned[2]["month_hour_median"])


def test_output_holds_readings_and_quality_indicators_but_no_simulator_metadata(cleaned):
    assert set(cleaned[0].columns) == {*SENSORS, "Fault", "is_gap", "n_suspect_spike", "n_suspect_frozen", "n_imputed"}


def test_row_counts_reconcile(raw, cleaned):
    data = cleaned[0]
    assert len(raw) - raw["Timestamp"].duplicated().sum() + data["is_gap"].sum() == len(data)


@pytest.fixture
def segment():
    """Two days of gently varying readings with no repeats and no jumps."""
    index = pd.date_range("2026-03-01", periods=192, freq="15min", name="Timestamp")
    base = {"Outdoor_Temp_C": 27, "Indoor_Temp_C": 23.5, "Humidity_%": 65, "Chiller_Load_%": 80,
            "Supply_Air_Temp_C": 14.5, "Return_Air_Temp_C": 21.7, "Power_kW": 300, "COP": 5.0, "Vibration_mm_s": 0.9}
    wiggle = (pd.Series(range(192), index=index) % 3 - 1) * 0.01
    frame = pd.DataFrame({sensor: value + wiggle for sensor, value in base.items()}, index=index)
    return frame.assign(Fault=0)


def test_long_flat_run_is_removed_but_saturated_load_is_kept(segment, cleaned):
    params = cleaned[2]
    rows = segment.index[50:90]
    segment.loc[rows, "Indoor_Temp_C"] = 23.9
    segment.loc[rows, "Chiller_Load_%"] = 100.0
    data = clean(segment.reset_index(), params)[0]
    assert (data.loc[rows, "Chiller_Load_%"] == 100).all()
    removed_from = params["frozen_remove_run"]["Indoor_Temp_C"] - 1
    assert (data.loc[rows[:removed_from], "Indoor_Temp_C"] == 23.9).all()
    assert (data.loc[rows[removed_from:], "n_imputed"] >= 1).all()
    assert (data.loc[rows[7:], "n_suspect_frozen"] >= 1).all()


def test_moderate_jump_is_kept_with_indicator_and_extreme_jump_removed(segment, cleaned):
    params = cleaned[2]
    flag_at = params["spike_flag_at"]["Supply_Air_Temp_C"]
    remove_at = params["spike_remove_at"]["Supply_Air_Temp_C"]
    moderate, extreme = segment.index[60], segment.index[120]
    segment.loc[moderate, "Supply_Air_Temp_C"] = 14.5 + (flag_at + remove_at) / 2
    segment.loc[extreme, "COP"] = 5.0 + 1.5 * params["spike_remove_at"]["COP"]
    segment.loc[extreme, "Vibration_mm_s"] = 0.9 + 3 * params["spike_remove_at"]["Vibration_mm_s"]
    data = clean(segment.reset_index(), params)[0]
    assert data.loc[moderate, "Supply_Air_Temp_C"] == pytest.approx(segment.loc[moderate, "Supply_Air_Temp_C"])
    assert data.loc[moderate, "n_suspect_spike"] == 1 and data.loc[moderate, "n_imputed"] == 0
    assert data.loc[extreme, "COP"] == pytest.approx(5.0, abs=0.05) and data.loc[extreme, "n_imputed"] == 1
    assert data.loc[extreme, "Vibration_mm_s"] == pytest.approx(segment.loc[extreme, "Vibration_mm_s"])
