"""Dataset diagnostics use training rows only, and their accounting adds up."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset_checks import (cleaning_score, no_skill_baseline, single_signal_auc, threshold_baselines,  # noqa: E402
                            training_frame)
from generate_data import generate, load_config  # noqa: E402
from preprocessing import SENSORS, TRAIN_END, clean  # noqa: E402


@pytest.fixture(scope="module")
def built():
    tables = generate(load_config())
    data, flags, _ = clean(tables["raw"])
    return tables, data, flags


def test_training_diagnostics_ignore_validation_and_test_sensor_values(built):
    tables, data, _ = built
    events = tables["fault_events"]
    altered = data.copy()
    later = altered.index >= TRAIN_END
    altered.loc[later, SENSORS] = altered.loc[later, SENSORS] * 3 + 7

    results = []
    for frame in [data, altered]:
        train, fault, onsets, label, scored = training_frame(frame, events)
        assert train.index.max() < pd.Timestamp(TRAIN_END)
        assert train.index[scored].max() < pd.Timestamp(TRAIN_END) - pd.Timedelta(days=14)
        results.append((single_signal_auc(train, events, label, scored),
                        threshold_baselines(train, events, onsets, fault, budgets=(0.5,))))
    assert results[0] == results[1]


def test_no_skill_baseline_respects_the_false_alert_budget(built):
    tables, data, _ = built
    _, fault, onsets, _, _ = training_frame(data, tables["fault_events"])
    for name, result in no_skill_baseline(onsets, fault).items():
        assert result["false_alerts_per_month"] <= float(name.split("_")[1])
        assert 0 <= result["expected_early"] <= result["expected_detected"] <= len(onsets)


def test_every_injected_error_is_accounted_for(built):
    tables, data, flags = built
    score = cleaning_score(data, tables["corruption_log"], flags)
    for issue in ["invalid", "outlier", "frozen"]:
        part = score[issue]
        assert part["removed"] + part["flagged_but_kept"] + part["not_noticed"] == part["injected"]
    assert score["invalid"]["removed"] == score["invalid"]["injected"]


def test_exported_scenario_files_hold_training_rows_only():
    files = sorted((ROOT / "data" / "scenarios").glob("*.csv"))
    if not files:
        pytest.skip("run python src/eda.py to create the scenario files")
    for path in files:
        assert pd.to_datetime(pd.read_csv(path)["Timestamp"]).max() < pd.Timestamp(TRAIN_END), path.name
