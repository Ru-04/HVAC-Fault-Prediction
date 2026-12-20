"""Sequences, alerts, operating points and prediction files."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import WARMUP  # noqa: E402
from evaluation import alert_state, evaluate_alerts, operating_point, row_metrics, score_notifications  # noqa: E402
from modeling import SEQUENCE, available, make_sequences  # noqa: E402

FORBIDDEN = ["fault", "label", "onset", "scenario", "phase", "event", "hidden", "degradation", "split", "scored"]


def test_each_sequence_ends_on_its_target_row():
    matrix = np.column_stack([np.arange(1000), -np.arange(1000)]).astype("float32")
    ends = np.array([SEQUENCE - 1, 500, 999])
    sequences = make_sequences(matrix, ends)
    assert sequences.shape == (3, SEQUENCE, 2)
    assert list(sequences[:, -1, 0]) == list(ends)
    assert list(sequences[:, 0, 0]) == list(ends - SEQUENCE + 1)
    with pytest.raises(AssertionError):
        make_sequences(matrix, [10])


def test_no_sequence_crosses_a_long_gap():
    index = pd.date_range("2026-01-01", periods=2000, freq="15min")
    data = pd.DataFrame({"is_gap": False}, index=index)
    data.iloc[1000:1008, 0] = True      # 2 h
    data.iloc[1500:1502, 0] = True      # 30 min
    usable = available(data)
    assert not usable[:WARMUP].any()
    assert usable[999] and not usable[1008:1008 + SEQUENCE - 1].any() and usable[1007 + SEQUENCE]
    assert not usable[1500] and usable[1502]


def test_alert_state_covers_each_alert_and_duplicates_are_counted():
    above = np.zeros(96 * 40, dtype=bool)
    onset = 96 * 30
    above[onset - 96 * 12:onset - 96 * 10] = True      # first warning, closes after 24 h below
    above[onset - 96 * 5:onset - 96 * 4] = True        # second warning for the same fault
    starts, state = alert_state(above)
    assert len(starts) == 2 and all(state[s] for s in starts) and not state[starts[0] - 1]
    result = score_notifications(starts, [onset], np.zeros(len(above), dtype=int))
    assert (result["detected"], result["early"], result["duplicate_alerts"], result["false_alerts"]) == (1, 1, 1, 0)


def test_row_metrics_from_a_known_confusion_matrix():
    result = row_metrics([1, 1, 0, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.1], 0.5)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 2)
    assert result["precision"] == result["recall"] == 0.5
    assert result["false_positive_rate"] == pytest.approx(1 / 3)


def test_operating_point_stays_within_the_false_alert_budget():
    rng = np.random.default_rng(0)
    n, onset = 96 * 90, 96 * 60
    label = np.zeros(n, dtype=int)
    label[onset - 96 * 14:onset] = 1
    score = rng.random(n) * 0.6 + 0.5 * label
    fault = np.zeros(n, dtype=int)
    scored = np.ones(n, dtype=bool)
    point = operating_point(score, fault, [onset], label, scored, budget=0.5)
    result = evaluate_alerts(score, point["threshold"], point["k"], fault, [onset])[0]
    assert result["false_alerts_per_month"] <= 0.5 and result["early"] == 1


def test_frozen_models_use_only_sensor_derived_features():
    path = ROOT / "models" / "frozen.json"
    if not path.exists():
        pytest.skip("run python src/select_thresholds.py first")
    approaches = json.loads(path.read_text())["approaches"]
    dictionary = set(pd.read_csv(ROOT / "outputs" / "metrics" / "feature_dictionary.csv")["feature"])
    for name, entry in approaches.items():
        for feature in entry.get("features", []):
            assert feature in dictionary, (name, feature)
            assert not any(word in feature for word in FORBIDDEN), (name, feature)


def test_prediction_file_covers_every_test_timestamp_for_each_model():
    path = ROOT / "outputs" / "predictions" / "test_predictions.csv"
    if not path.exists():
        pytest.skip("run python src/evaluate.py test first")
    table = pd.read_csv(path, parse_dates=["timestamp"])
    assert list(table.columns)[:7] == ["timestamp", "model", "label", "fault", "scored", "score",
                                       "failure_probability_percent"]
    assert {"alert_open_0.5", "new_alert_0.5", "alert_open_1.0", "new_alert_1.0"} <= set(table.columns)
    expected = pd.date_range("2027-03-14", "2027-06-30 23:45", freq="15min")
    assert set(table["model"]) == {"Random Forest", "XGBoost", "LSTM"}
    for _, part in table.groupby("model"):
        assert list(part["timestamp"]) == list(expected)
        assert part["failure_probability_percent"].dropna().between(0, 100).all()
        assert not (part["new_alert_0.5"] > part["alert_open_0.5"]).any()
