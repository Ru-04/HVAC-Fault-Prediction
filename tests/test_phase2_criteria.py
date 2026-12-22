"""Regression tests for the false-alert denominator, event matching and the acceptance-criteria checks (all on tiny hand-made data)."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phase2 import alerts, criteria as C  # noqa: E402

DAY = 96


def unit(n_days=100, onset_day=None, high_days=(), scored_off=()):
    n = n_days * DAY
    score, fault, scored = np.zeros(n, "float32"), np.zeros(n, int), np.ones(n, bool)
    onsets = np.array([], int)
    if onset_day is not None:
        o = onset_day * DAY
        fault[o:o + 2 * DAY] = 1
        scored[o:o + 2 * DAY] = False
        onsets = np.array([o])
    for a, b in high_days:
        score[a * DAY:b * DAY] = 1.0
    for a, b in scored_off:
        scored[a * DAY:b * DAY] = False
    return alerts.make_unit(0, "u", score, fault, onsets, np.zeros(n), scored, 14)


def stats(u):
    row = np.array([alerts.evaluate_unit(u, 0.5, 4, 24, "none")], float)
    return row, alerts.summarize(row, np.ones(1, bool))


def test_false_alert_rate_uses_scored_time():
    row, s = stats(unit(n_days=100, high_days=[(10, 11)], scored_off=[(50, 100)]))
    assert s["false_alerts"] == 1 and s["alerts"] == 1
    assert s["chiller_months"] == pytest.approx(50 / 30.44)
    assert s["fa_per_chiller_month"] == pytest.approx(30.44 / 50)
    assert s["fa_per_chiller_month_calendar"] == pytest.approx(30.44 / 100)
    assert alerts.months(row) == pytest.approx(50 / 30.44)


def test_event_matching_early_late_false_duplicate_undetermined():
    _, s = stats(unit(onset_day=40, high_days=[(5, 6), (30, 31), (36, 37), (95, 96)]))
    assert (s["events"], s["detected"], s["early"]) == (1, 1, 1)
    assert s["false_alerts"] == 1            # day 5: no onset within 14 days
    assert s["duplicate_alerts"] == 1        # day 36: second alert for the same onset
    assert s["alerts"] == 4                  # day 95 is undetermined: not false, not a detection
    _, late = stats(unit(onset_day=40, high_days=[(36, 37)]))
    assert late["detected"] == 1 and late["early"] == 0
    _, during = stats(unit(onset_day=40, high_days=[(40, 41)]))
    assert during["detected"] == 0 and during["false_alerts"] == 0


def test_a_model_that_never_alerts_cannot_pass():
    _, s = stats(unit(onset_day=40))
    assert s["alerts"] == 0 and s["fa_per_chiller_month"] == 0
    passed, why = C.early_warning(s, {"early_share": 0.0})
    assert not passed and "no alerts raised" in why


GOOD = {"early_share": 0.6, "fa_per_chiller_month": 0.4, "alerts": 30}


@pytest.mark.parametrize("fa,expected", [(0.0, True), (0.5, True), (0.500001, False), (0.51, False), (1.0, False), (np.nan, False), (None, False)])
def test_false_alert_limit_has_no_tolerance(fa, expected):
    assert C.early_warning({**GOOD, "fa_per_chiller_month": fa}, {"early_share": 0.2})[0] is expected


def test_early_share_needs_half_and_more_than_the_rule():
    assert C.early_warning(GOOD, {"early_share": 0.59})[0]
    assert not C.early_warning(GOOD, {"early_share": 0.6})[0]
    assert not C.early_warning({**GOOD, "early_share": 0.49}, {"early_share": 0.1})[0]
    assert not C.early_warning(GOOD, {"early_share": np.nan})[0]


def test_missing_values_never_pass():
    for bad in (None, np.nan):
        assert not C.lift(bad) and not C.interval(bad)
        assert not C.calibration(bad, 0.2) and not C.stress(bad, 0.3) and not C.folds_and_pilot(4, bad, 0.5)
    assert C.calibration(0.2, 0.2) and not C.calibration(0.21, 0.2)
    assert C.stress(0.15, 0.3) and not C.stress(0.149, 0.3)
    assert not C.folds_and_pilot(2, 0.9, 0.5)


def test_verdict_needs_every_criterion_on_both_sides():
    allpass = {"1": True, "2": True}
    assert C.verdict(allpass, allpass) == "meaningful advantage"
    assert C.verdict({"1": True, "2": False}, allpass) == "no demonstrated meaningful advantage"
    assert C.verdict(allpass, {"1": True, "2": None}) == "no demonstrated meaningful advantage"
    assert C.verdict(allpass, {}) == "no demonstrated meaningful advantage"
    assert C.verdict(allpass, None) == "final test not run"
