"""Data versions stay reproducible and separate; version 2 changes only what it claims to change."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generate_data import data_paths, generate, load_config, save  # noqa: E402

CONFIGS = {"v1": "generation_config_v1.json", "v2": "generation_config.json"}
FIRST_SUBMISSION_SHA = "a6b75ed64106b129"  # raw file reviewed at the first G2 submission


@pytest.fixture(scope="module")
def configs():
    return {version: load_config(ROOT / "config" / name) for version, name in CONFIGS.items()}


@pytest.fixture(scope="module")
def versions(configs):
    return {version: generate(config) for version, config in configs.items()}


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_saved_version_is_reproduced_byte_for_byte(version, configs, versions, tmp_path):
    raw_path, meta_dir = data_paths(version)
    recorded = json.loads((meta_dir / "generation_summary.json").read_text())["raw_sha256"]
    rebuilt = save(versions[version], configs[version], configs[version]["seed"], tmp_path)["raw_sha256"]
    assert configs[version]["data_version"] == version
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == recorded == rebuilt


def test_first_submission_data_is_preserved():
    assert hashlib.sha256(data_paths("v1")[0].read_bytes()).hexdigest().startswith(FIRST_SUBMISSION_SHA)


def test_a_version_is_never_overwritten_with_different_data(configs, versions, tmp_path):
    save(versions["v2"], configs["v2"], 42, tmp_path)
    path = data_paths("v2", tmp_path)[0]
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        save(versions["v1"], configs["v2"], 42, tmp_path)
    assert path.read_bytes() == before


def test_fault_schedule_and_labels_are_unchanged_between_versions(versions):
    pd.testing.assert_frame_equal(versions["v1"]["fault_events"], versions["v2"]["fault_events"])
    np.testing.assert_array_equal(versions["v1"]["clean_truth"]["Fault"], versions["v2"]["clean_truth"]["Fault"])


def dips(tables, kind):
    return tables["disturbances"].query("kind == @kind")


@pytest.mark.parametrize("kind", ["efficiency_dip", "capacity_dip"])
def test_dips_avoid_fault_episodes_and_appear_outside_every_warning_window(kind, configs, versions):
    events, found = versions["v2"]["fault_events"], dips(versions["v2"], kind)
    assert len(found) == configs["v2"]["disturbances"][kind]["count"]
    for d in found.itertuples():
        for e in events.itertuples():
            assert d.end < e.degradation_start or d.start > e.recovery_end
    for start, end in configs["v2"]["splits"].values():
        inside = found[(found["start"] >= start) & (found["start"] < end)]
        assert any(all(d.end < e.onset - pd.Timedelta(days=14) or d.start > e.recovery_end for e in events.itertuples())
                   for d in inside.itertuples())


@pytest.mark.parametrize("kind", ["efficiency_dip", "capacity_dip"])
def test_dips_vary_in_size_duration_onset_recovery_and_sensor_effects(kind, versions):
    found = dips(versions["v2"], kind)
    hours = (found["end"] - found["start"]) / pd.Timedelta(hours=1)
    assert found["size"].nunique() > 4 and hours.nunique() > 4 and found["rise_hours"].nunique() > 4
    assert found["recovery"].nunique() >= 2
    assert found.filter(like="side_").dropna(axis=1).nunique().max() > 4


def test_setpoint_changes_go_both_ways_within_their_range(configs, versions):
    found = dips(versions["v2"], "setpoint_change")
    low, high = configs["v2"]["disturbances"]["setpoint_change"]["size"]
    assert (found["size"] > 0).any() and (found["size"] < 0).any()
    assert found["size"].abs().between(low - 0.001, high + 0.001).all()
    assert dips(versions["v1"], "setpoint_change").empty
