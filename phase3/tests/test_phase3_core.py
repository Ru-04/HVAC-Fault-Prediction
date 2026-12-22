"""Phase 3 checks: causality of new signals, calibration/evaluation separation, sealed-data protection, baseline integrity."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training", "phase3/src"):
    sys.path.insert(0, str(ROOT / p))
import p3common as C
import p03_detect
import snapshot
from phase2 import alerts, sealed


def series(n=96 * 120, seed=0):
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.Series(np.random.default_rng(seed).normal(size=n), index=idx)


def test_recent_baseline_is_causal():
    s = series()
    full = p03_detect.recent(s)
    cut = 96 * 90
    pd.testing.assert_series_equal(full.iloc[:cut], p03_detect.recent(s.iloc[:cut]))


def test_recent_baseline_lags_by_three_weeks():
    """A step change stays fully visible for 21 days, then is slowly absorbed."""
    s = series() * 0
    s.iloc[96 * 60:] = 1.0
    r = p03_detect.recent(s)
    assert (r.iloc[96 * 60: 96 * 80] == 1.0).all()
    assert r.iloc[-1] == 0.0


def test_averaged_window_is_trailing():
    s = series()
    full = p03_detect.averaged(s, 7, True)
    cut = 96 * 70
    np.testing.assert_allclose(full.iloc[:cut].to_numpy(), p03_detect.averaged(s.iloc[:cut], 7, True).to_numpy(), rtol=1e-5)


def test_nested_choice_never_sees_the_evaluation_fold():
    folds = np.array([0, 0, 1, 1])
    stats = np.zeros((2, 4, len(alerts.STAT)))
    seen = []

    def choose(st, mask):
        seen.append(mask.copy())
        return 0

    C.nested(["a", "b"], stats, folds, choose)
    assert [list(m) for m in seen] == [[False, False, True, True], [True, True, False, False]]


def test_nested_without_a_qualifying_setting_raises_no_alerts():
    folds = np.array([0, 1])
    stats = np.ones((1, 2, len(alerts.STAT)))
    tot, chosen = C.nested(["a"], stats, folds, lambda st, m: None)
    assert chosen == {0: None, 1: None}
    assert (tot[:, C.col("alerts")] == 0).all() and (tot[:, C.col("false")] == 0).all()
    assert (tot[:, C.col("faults")] == 1).all()


def test_alert_precision_counts_duplicates_as_true():
    tot = np.zeros((1, len(alerts.STAT)))
    for name, v in (("faults", 2), ("detected", 1), ("duplicate", 1), ("false", 2), ("scored_rows", 96 * 30), ("rows", 96 * 30)):
        tot[0, C.col(name)] = v
    assert C.describe(tot)["alert_precision"] == pytest.approx(0.5)


def test_no_phase3_code_names_a_sealed_set_or_chiller():
    pattern = re.compile(r"final_test|FIN0|FIR0")
    for path in (ROOT / "phase3" / "src").glob("*.py"):
        assert not pattern.search(path.read_text(encoding="utf-8")), path.name


def test_loaders_still_refuse_sealed_sets():
    with pytest.raises(sealed.SealedAccessError):
        C.fleet.load_set(sealed.SEALED_PREFIX, "A")


def test_snapshot_compare_reports_changes():
    old = {"a": {"size": 1, "sha256": "x"}, "b": {"size": 1, "sha256": "y"}}
    new = {"a": {"size": 1, "sha256": "z"}, "c": {"size": 1, "sha256": "w"}}
    assert snapshot.compare(old, new) == {"changed": ["a"], "removed": ["b"], "new": ["c"]}


@pytest.mark.skipif(not snapshot.OUT.exists(), reason="no baseline snapshot")
def test_no_pre_existing_file_changed():
    import json
    diff = snapshot.compare(json.loads(snapshot.OUT.read_text())["files"], snapshot.current())
    # the only removals allowed are those the owner authorised for the V5 clean-up, recorded one path per line
    log = snapshot.ROOT / "phase3" / "outputs_v5" / "cleanup" / "deleted_files.txt"
    authorised = set(log.read_text().split("\n")) if log.exists() else set()
    assert diff["changed"] == [] and [p for p in diff["removed"] if p not in authorised] == []


def test_score_transforms_are_causal():
    import p16_alerts
    s = np.random.default_rng(1).random(96 * 120).astype("float32")
    for mode in ("shift", "robust_z"):
        full = p16_alerts.transform(s, mode, (.3, .1))
        np.testing.assert_allclose(full[: 96 * 80], p16_alerts.transform(s[: 96 * 80], mode, (.3, .1)), rtol=1e-6)


def test_hysteresis_holds_between_the_two_levels():
    import p16_alerts
    got = p16_alerts.hysteresis(np.array([0.1, 0.8, 0.5, 0.5, 0.2, 0.5]), hi=0.7, lo=0.4)
    assert got.tolist() == [False, True, True, True, False, False]


def test_cooldown_of_zero_equals_the_project_alert_rule():
    import p16_alerts
    from evaluation import alert_state
    above = np.random.default_rng(2).random(5000) > .4
    a, sa = alert_state(above, 4, close_after=8, expire_after=300)
    b, sb = p16_alerts.with_cooldown(above, 4, 8, 300, 0)
    assert a == b and (sa == sb).all()
    c, _ = p16_alerts.with_cooldown(above, 4, 8, 300, 500)
    assert all(y - x >= 500 for x, y in zip(c, c[1:]))


def test_new_features_are_causal():
    import p3features
    chillers = C.fleet.load_set("development", "A", "P0")
    data = chillers[sorted(chillers)[0]]["data"].iloc[: 96 * 200]
    cut = 96 * 150
    for fn in (p3features.recent_features, p3features.degradation_features, p3features.history_features):
        full, part = fn(data), fn(data.iloc[:cut])
        pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-4, atol=1e-6)


def test_rank_transform_is_causal():
    import p16_alerts
    s = np.random.default_rng(3).random(96 * 120).astype("float32")
    fallback = np.sort(np.random.default_rng(4).random(500))
    np.testing.assert_allclose(p16_alerts.rank(s, fallback)[: 96 * 80], p16_alerts.rank(s[: 96 * 80], fallback))


def _one_chiller(days=200):
    chillers = C.fleet.load_set("development", "A", "P0")
    return chillers[sorted(chillers)[0]]["data"].iloc[: 96 * days]


@pytest.mark.parametrize("name", ["w7", "w30", "lag42", "ew", "freeze", "refit"])
def test_normalization_variants_are_causal(name):
    import p06b_norm
    data = _one_chiller()
    cut = 96 * 150
    full, part = p06b_norm.variant_features(data, name), p06b_norm.variant_features(data.iloc[:cut], name)
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-3, atol=1e-4)


def test_physics_features_and_indicators_are_causal():
    import p07b_physics
    data = _one_chiller()
    cut = 96 * 150
    for fn in (p07b_physics.physics_features, p07b_physics.indicators):
        full, part = fn(data), fn(data.iloc[:cut])
        pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-3, atol=1e-4)


def test_no_new_feature_comes_from_simulator_metadata():
    """Feature builders take only the cleaned sensor table and the observed Fault flag."""
    import inspect, p3features, p06b_norm, p07b_physics
    for fn in (p3features.recent_features, p3features.degradation_features, p3features.history_features, p06b_norm.variant_features,
               p07b_physics.physics_features, p07b_physics.indicators):
        source = inspect.getsource(fn)
        assert "metadata" not in source and "events" not in source and "hidden" not in source, fn.__name__


def test_long_window_features_are_causal():
    """Cutting the data at row `cut` must not change any feature value before `cut` (no future rows are used)."""
    import p3long
    data = _one_chiller()
    cut = 96 * 150
    full, part = p3long.long_features(data), p3long.long_features(data.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-3, atol=1e-4)


def test_long_window_features_use_only_sensor_columns_and_the_observed_fault_flag():
    import inspect, p3long
    source = inspect.getsource(p3long.long_features) + inspect.getsource(p3long.dt_resid)
    assert "metadata" not in source and "events" not in source and "hidden" not in source


def test_seven_day_expiry_matches_the_project_alert_state_and_renotifies():
    """with_cooldown(cooldown=0) is the project alert rule; a still-high score notifies again when the expiry (7 days) is shorter than the run."""
    import p16_alerts as P16
    from evaluation import alert_state
    rng = np.random.default_rng(0)
    above = rng.random(5000) > .4
    for expiry in (96 * 14, 96 * 7):
        a, sa = alert_state(above, 4, 96, expiry); b, sb = P16.with_cooldown(above, 4, 96, expiry, 0)
        assert list(a) == list(b) and (sa == sb).all()
    high = np.ones(96 * 20, bool)
    starts, state = P16.with_cooldown(high, 4, 96, 96 * 7, 0)
    assert len(starts) == 3 and state.all() is not None
    assert len(P16.with_cooldown(high, 4, 96, 96 * 14, 0)[0]) == 2
