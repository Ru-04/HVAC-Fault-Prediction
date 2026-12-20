"""Features and target: causal, correctly labelled, split cleanly, and free of simulator metadata."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import LONG_GAP, WARMUP, target_table  # noqa: E402
from features import build_features, feature_set, prepare  # noqa: E402
from generate_data import data_paths, load_config  # noqa: E402
from preprocessing import SENSORS, load_raw  # noqa: E402

FORBIDDEN = ["fault", "label", "onset", "scenario", "phase", "event", "hidden", "degradation", "split", "scored"]


@pytest.fixture(scope="module")
def splits():
    return load_config()["splits"]


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def built(raw, splits):
    return prepare(raw, splits)


@pytest.fixture(scope="module")
def events():
    meta = data_paths(load_config()["data_version"])[1]
    return pd.read_csv(meta / "fault_events.csv", parse_dates=["onset", "fault_end"])


def test_future_readings_never_change_past_features(raw, splits, built):
    _, _, features, _, params = built
    for cut in [pd.Timestamp("2026-08-01"), pd.Timestamp("2027-04-20 12:00")]:
        altered = raw.copy()
        later = altered["Timestamp"] >= cut
        altered.loc[later, SENSORS] = altered.loc[later, SENSORS] * 1.7 + 3
        changed = prepare(altered, splits, params)[2]
        pd.testing.assert_frame_equal(features[features.index < cut], changed[changed.index < cut])


def test_learned_values_come_from_training_rows_only(raw, splits, built):
    altered = raw.copy()
    later = altered["Timestamp"] >= "2026-11-25"
    altered.loc[later, SENSORS] = altered.loc[later, SENSORS] * 2
    params = prepare(altered, splits)[4]["features"]
    for name, values in built[4]["features"]["coefficients"].items():
        np.testing.assert_allclose(params["coefficients"][name], values)
    assert params["limits"] == pytest.approx(built[4]["features"]["limits"])


def test_features_do_not_depend_on_the_fault_column(raw, splits, built):
    altered = raw.assign(Fault=np.random.default_rng(0).integers(0, 2, len(raw)))
    changed = prepare(altered, splits, built[4])[2]
    pd.testing.assert_frame_equal(built[2], changed)


def test_feature_count_names_and_dictionary(built):
    _, _, features, dictionary, _ = built
    assert 40 <= features.shape[1] <= 70
    assert list(dictionary["feature"]) == list(features.columns)
    assert not [name for name in features.columns if any(word in name.lower() for word in FORBIDDEN)]
    assert dictionary.drop(columns="tags").astype(str).apply(lambda c: c.str.len() > 0).all().all()


def test_ablation_sets_really_drop_the_load_reading(built):
    data, _, features, dictionary, params = built
    altered = data.assign(**{"Chiller_Load_%": data["Chiller_Load_%"] * 0.5})
    changed = build_features(altered, params["features"])[0]
    keep = feature_set(dictionary, "no_load")
    pd.testing.assert_frame_equal(features[keep], changed[keep])
    assert "load" not in keep and "output_per_load" not in keep
    ratio_free = feature_set(dictionary, "no_ratio")
    assert "load" in ratio_free
    assert not [n for n in ratio_free if n.startswith(("output_per_load", "cooling_output"))]


def test_onsets_and_labels_match_the_simulated_events(built, events):
    targets = built[1]
    assert list(targets.index[targets["onset"]]) == list(events["onset"])
    expected = np.zeros(len(targets), dtype=bool)
    for onset in events["onset"]:
        expected |= (targets.index >= onset - pd.Timedelta(days=14)) & (targets.index < onset)
    known = targets["label"].notna().to_numpy()
    np.testing.assert_array_equal(targets["label"].to_numpy()[known] == 1, expected[known])
    scored = targets["scored"].to_numpy()
    assert not targets.loc[scored, "fault"].any() and known[scored].all()


def test_splits_are_ordered_purged_and_label_windows_do_not_overlap(built, splits):
    targets = built[1]
    previous_end = None
    for name, (start, end) in splits.items():
        times = targets.index[(targets["split"] == name) & targets["scored"]]
        assert times.min() >= pd.Timestamp(start)
        assert times.max() + pd.Timedelta(days=14) < pd.Timestamp(end)     # outcome known inside the split
        if previous_end is not None:
            assert times.min() >= previous_end
        previous_end = times.max() + pd.Timedelta(days=14)
    assert not targets["scored"].iloc[:WARMUP].any()


def test_unknown_outcomes_stay_unknown():
    index = pd.date_range("2026-01-01", periods=96 * 60, freq="15min")
    data = pd.DataFrame({"Fault": 0.0, "is_gap": False}, index=index)
    gap = slice(96 * 30, 96 * 30 + LONG_GAP)
    data.iloc[gap, 0] = np.nan
    data.iloc[gap, 1] = True
    label = target_table(data, {"train": ["2026-01-01", "2026-03-02"]})["label"]
    assert np.isnan(label.iloc[96 * 20])                  # a long gap lies in the next 14 days
    assert label.iloc[96 * 10] == 0                       # nothing hidden in its window
    assert np.isnan(label.iloc[-1])                       # the data ends before the window does
