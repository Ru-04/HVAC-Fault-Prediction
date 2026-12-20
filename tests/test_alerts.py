"""Target and alert rules checked on small hand-built cases."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation import future_onset_label, notifications, onset_positions, score_notifications  # noqa: E402


def test_episodes_closer_than_a_day_count_once():
    fault = np.zeros(1000, dtype=int)
    fault[100:110] = fault[150:160] = fault[500:510] = 1
    assert list(onset_positions(fault)) == [100, 500]


def test_label_covers_the_horizon_before_onset_only():
    label = future_onset_label(20, [10], horizon=4)
    assert list(np.flatnonzero(label)) == [6, 7, 8, 9]


def test_alert_needs_persistence_and_reopens_after_expiry():
    above = np.zeros(40, dtype=bool)
    above[2:4] = True      # too short to open
    above[10:40] = True
    assert notifications(above, k=4, close_after=5, expire_after=12) == [13, 25, 37]


def test_lead_time_and_false_alerts():
    fault = np.zeros(96 * 60, dtype=int)
    onset = 96 * 30
    result = score_notifications([96 * 2, onset - 96 * 10], [onset], fault)
    assert result["detected"] == 1 and result["early"] == 1 and result["mean_lead_days"] == 10
    assert round(result["false_alerts_per_month"], 3) == round(1 / (60 / 30.44), 3)


def test_missed_fault_has_no_lead_and_late_alert_is_not_early():
    fault = np.zeros(96 * 90, dtype=int)
    onsets = [96 * 30, 96 * 70]
    result = score_notifications([onsets[0] - 96 * 2], onsets, fault)
    assert result["leads"] == [2, None]
    assert result["detected"] == 1 and result["early"] == 0
