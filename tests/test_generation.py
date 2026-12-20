"""Checks on the generator: reproducibility, schema, events, labels and physical consistency."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generate_data import COLUMNS, SENSORS, generate, load_config  # noqa: E402


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def tables(config):
    return generate(config, seed=42)


def fault_onsets(fault, timestamps, merge_hours=24):
    """Onsets of independent episodes: Fault=1 runs separated by at least `merge_hours`."""
    on = timestamps[fault == 1].reset_index(drop=True)
    return on[(on.diff() > pd.Timedelta(hours=merge_hours)) | on.diff().isna()].reset_index(drop=True)


def test_same_seed_reproduces_and_other_seed_differs(config, tables):
    again, other = generate(config, seed=42), generate(config, seed=7)
    for name in ["raw", "corruption_log", "disturbances", "fault_events"]:
        pd.testing.assert_frame_equal(tables[name], again[name])
    assert not tables["clean_truth"][SENSORS].equals(other["clean_truth"][SENSORS])


def test_saved_raw_file_matches_checksum():
    summary = json.loads((ROOT / "data/metadata/generation_summary.json").read_text())
    assert hashlib.sha256((ROOT / "data/raw/hvac_raw.csv").read_bytes()).hexdigest() == summary["raw_sha256"]


def test_schema_and_row_counts(tables):
    assert list(tables["raw"].columns) == COLUMNS  # no scenario or degradation column can leak in
    truth = tables["clean_truth"]
    assert len(truth) == 52416
    assert truth["Timestamp"].diff().dropna().eq(pd.Timedelta("15min")).all()
    assert truth[COLUMNS].notna().all().all()
    assert len(tables["raw"]) == 52416 - 240 + 40


def test_fourteen_independent_faults_matching_metadata(tables):
    truth, events = tables["clean_truth"], tables["fault_events"]
    onsets = fault_onsets(truth["Fault"], truth["Timestamp"])
    assert len(onsets) == 14
    assert list(onsets) == list(events["onset"])
    expected = np.zeros(len(truth), dtype=int)
    for event in events.itertuples():
        expected[(truth["Timestamp"] >= event.onset) & (truth["Timestamp"] < event.fault_end)] = 1
    np.testing.assert_array_equal(truth["Fault"], expected)
    assert 0.01 <= truth["Fault"].mean() <= 0.05


def test_cooling_load_cop_and_power_are_consistent(tables):
    p = tables["physics"]
    np.testing.assert_allclose(p["cooling_kw"], np.minimum(p["demand_kw"], p["capacity_kw"]))
    np.testing.assert_allclose(p["Power_kW"] * p["COP"], p["cooling_kw"])
    np.testing.assert_allclose(p["Chiller_Load_%"], 100 * p["cooling_kw"] / p["capacity_kw"])
    assert p["Chiller_Load_%"].max() <= 100 + 1e-9
    saturated = p["demand_kw"] > p["capacity_kw"]
    assert np.allclose(p.loc[saturated, "Chiller_Load_%"], 100)


def test_corruption_is_logged_and_leaves_fault_and_onsets_alone(config, tables):
    log, raw, truth = tables["corruption_log"], tables["raw"], tables["clean_truth"]
    counts = log["issue"].value_counts()
    assert counts["invalid"] == 30 and counts["outlier"] == 60 and counts["gap"] == 240
    assert counts["duplicate_exact"] + counts["duplicate_conflicting"] == 40
    assert raw["Timestamp"].duplicated().sum() == 40
    merged = raw.drop_duplicates("Timestamp").merge(truth[["Timestamp", "Fault"]], on="Timestamp", suffixes=("", "_truth"))
    assert (merged["Fault"] == merged["Fault_truth"]).all()
    gap_times = pd.to_datetime(log.loc[log["issue"] == "gap", "Timestamp"])
    for onset in tables["fault_events"]["onset"]:
        assert (gap_times - onset).abs().min() >= pd.Timedelta(hours=24)


def test_events_leave_healthy_time_and_evaluable_windows(config, tables):
    events = tables["fault_events"]
    healthy_between = events["degradation_start"].iloc[1:].values - events["recovery_end"].iloc[:-1].values
    assert healthy_between.min() >= np.timedelta64(5, "D")
    for start, end in config["splits"].values():
        inside = events[(events["onset"] >= start) & (events["onset"] < end)]
        assert len(inside) >= 3
        # every onset has its full 14-day warning window scored before the split's purge
        assert (inside["onset"] <= pd.Timestamp(end) - pd.Timedelta(days=14)).all()
    for split in ["val", "test"]:
        start, end = map(pd.Timestamp, config["splits"][split])
        inside = events[(events["onset"] >= start) & (events["onset"] < end)]
        assert (inside["onset"] >= start + pd.Timedelta(days=14)).all()


def test_false_precursors_cover_every_split_and_never_precede_a_fault(config, tables):
    precursors = tables["disturbances"].query("kind == 'false_precursor'")
    assert len(precursors) == 6
    for start, end in config["splits"].values():
        assert ((precursors["start"] >= start) & (precursors["start"] < end)).any()
    for p in precursors.itertuples():
        for onset in tables["fault_events"]["onset"]:
            assert not (onset - pd.Timedelta(days=14) <= p.end and p.start <= onset)
