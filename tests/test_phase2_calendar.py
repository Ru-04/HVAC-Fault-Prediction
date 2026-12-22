"""The days-since-last-fault rule (and the sensor rules) must use only information available at the prediction time."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phase2 import baselines  # noqa: E402


def frame(n=96 * 90, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"Vibration_mm_s": rng.normal(2, .1, n), "COP": rng.normal(5, .1, n), "Supply_Air_Temp_C": rng.normal(12, .2, n),
                      "Power_kW": rng.normal(200, 5, n), "Chiller_Load_%": rng.uniform(40, 90, n), "Fault": 0.0},
                     index=pd.date_range("2026-01-01", periods=n, freq="15min"))
    for day in (20, 55):
        d.iloc[day * 96:(day + 2) * 96, d.columns.get_loc("Fault")] = 1.0
    return d


def test_calendar_rule_counts_from_the_last_past_fault_only():
    d = frame()
    s = baselines.rule_scores(d)["calendar"]
    assert s[10 * 96] == 10                                    # before any fault: days since the start of the record
    assert s[21 * 96] == 0 and abs(s[30 * 96] - (30 - 22 + 1 / 96)) < 1e-4
    assert s[50 * 96] > s[40 * 96]                             # the coming fault at day 55 has no influence


def test_future_rows_and_future_faults_do_not_change_past_scores():
    d = frame()
    full = baselines.rule_scores(d)
    for cut in (96 * 31, 96 * 40, 96 * 56, 96 * 70):
        changed = d.copy()
        changed.iloc[cut:] = changed.iloc[cut:] * 3.0
        changed.iloc[cut:, changed.columns.get_loc("Fault")] = 1.0
        for other in (baselines.rule_scores(changed), baselines.rule_scores(d.iloc[:cut])):
            for name in full:
                assert np.allclose(full[name][:cut], other[name][:cut], equal_nan=True), (name, cut)
