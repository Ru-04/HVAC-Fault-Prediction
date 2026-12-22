"""V5 tests. Run on their own (they redirect the pipeline's data paths to V5, which would disturb the Original tests in the same session):

    python -m pytest phase3/tests_v5 -q

Tests that need generated V5 data or finished results skip with a reason when those files are absent.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
V5_DATA = ROOT / "data" / "fleet_v5"
V5_OUT = ROOT / "phase3" / "outputs_v5"
needs_data = pytest.mark.skipif(not (V5_DATA / "development").exists(), reason="V5 data not generated")
needs_freeze = pytest.mark.skipif(not (V5_OUT / "frozen" / "frozen_config.json").exists(), reason="V5 not frozen yet")


# generator
@pytest.fixture(scope="module")
def episodes():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import generate_data as gd
    import gen_v5
    config = gd.load_config()
    index = pd.date_range("2026-01-01", periods=120 * 96, freq="15min")
    config["events"] = [{"id": "T1", "type": "mechanical", "onset": "2026-03-15 12:00", "degradation_days": 30, "fault_hours": 24},
                        {"id": "T2", "type": "cooling", "onset": "2026-04-20 06:00", "degradation_days": 20, "fault_hours": 24}]
    effects, fault, hidden, unsettled, records = gen_v5.simulate_fault_episodes_v5(index, config, np.random.default_rng(3))
    return index, effects, fault, hidden, records


def test_no_effect_before_degradation_starts(episodes):
    index, effects, _, hidden, records = episodes
    first = index.get_loc(records[0]["degradation_start"])
    assert all(np.allclose(v[:first], 0) for v in effects.values()) and np.allclose(hidden[:first], 0)


def test_fault_flag_covers_exactly_the_fault_hours(episodes):
    index, _, fault, _, records = episodes
    for r, hours in zip(records, (24, 24)):
        assert fault[index.get_loc(r["onset"]): index.get_loc(r["fault_end"])].all()
        assert index.get_loc(r["fault_end"]) - index.get_loc(r["onset"]) == hours * 4
    assert fault.sum() == 2 * 24 * 4


def test_fault_state_effect_size_is_not_amplified(episodes):
    """Just before the fault every channel is at (about) coefficient * severity, whatever its progression exponent."""
    index, effects, _, _, records = episodes
    r = records[0]
    last_ramp_row = index.get_loc(r["onset"]) - 1
    for key in ("vibration", "efficiency_loss"):
        ratio = effects[key][last_ramp_row] / (r[f"effect_{key}"] * r["severity"])
        assert 0.6 < ratio < 1.5, (key, ratio)


def test_leading_channel_moves_before_lagging_channel(episodes):
    index, effects, _, _, records = episodes
    r = records[0]
    assert r["gamma_vibration"] < r["gamma_efficiency_loss"]
    mid = index.get_loc(r["degradation_start"]) + (index.get_loc(r["onset"]) - index.get_loc(r["degradation_start"])) // 2
    share = lambda key: effects[key][mid] / (r[f"effect_{key}"] * r["severity"])
    assert share("vibration") > share("efficiency_loss")


def test_channel_exponents_stay_inside_declared_ranges(episodes):
    import gen_v5
    for r in episodes[4]:
        for key, (lo, hi) in gen_v5.CHANNEL_GAMMA[r["type"]].items():
            assert lo - 1e-3 <= r[f"gamma_{key}"] <= hi + 1e-3
        lo, hi = gen_v5.SHAPE[r["type"]]
        assert lo - 1e-3 <= r["shape"] <= hi + 1e-3


# data integrity
@needs_data
def test_v5_set_sizes_and_columns():
    from data_check import RAW_COLUMNS
    expected = {"development": 24, "validation": 12, "holdout_regular": 12, "holdout_irregular": 8}
    for name, n in expected.items():
        for variant in ("A", "B"):
            folders = sorted((V5_DATA / name / f"variant_{variant}").iterdir())
            assert len(folders) == n
            assert list(pd.read_csv(folders[0] / "raw.csv.gz", nrows=1).columns) == RAW_COLUMNS


@needs_data
def test_chiller_seeds_and_ids_are_unique_across_sets_and_fleets():
    seeds, ids = {}, {}
    for root, sets in ((V5_DATA, None), (ROOT / "data" / "fleet_v4_precursor", None), (ROOT / "data" / "fleet_v3", ["development", "pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev"])):
        for st in (sets or [p.name for p in root.iterdir() if p.is_dir()]):
            for path in (root / st / "variant_A").glob("*/chiller.json"):
                seeds[(root.name, st, path.parent.name)] = json.loads(path.read_text())["seed"]
    assert len(set(seeds.values())) == len(seeds)
    v5_ids = [k[2] for k in seeds if k[0] == "fleet_v5"]
    assert len(v5_ids) == len(set(v5_ids)) == 56


@needs_data
def test_variants_a_and_b_share_the_same_fault_events():
    for st in ("development", "holdout_irregular"):
        for path in sorted((V5_DATA / st / "variant_A").glob("*/metadata/fault_events.csv"))[:4]:
            other = V5_DATA / st / "variant_B" / path.parents[1].name / "metadata" / "fault_events.csv"
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(other))


@needs_data
def test_sealed_sets_are_not_reachable_from_v5_paths():
    import v5env
    from phase2 import fleetio, sealed
    assert fleetio.FLEET == V5_DATA
    with pytest.raises(Exception):
        fleetio.chiller_dirs("final_test", "A")


# features and labels
@pytest.fixture(scope="module")
def clean_chiller():
    path = V5_OUT / "cache_phase2" / "clean_development_A_P0.joblib"
    if not path.exists():
        pytest.skip("V5 development cache not built")
    import joblib
    return joblib.load(path)["V5D01"]


def test_v5_features_use_only_past_rows(clean_chiller):
    import features_v5
    data = clean_chiller["data"]
    cut = 30000
    full = features_v5.v5_features(data.iloc[:cut + 8000])
    prefix = features_v5.v5_features(data.iloc[:cut])
    np.testing.assert_allclose(full.iloc[:cut].to_numpy(float), prefix.to_numpy(float), rtol=1e-4, atol=1e-5, equal_nan=True)


def test_label_is_one_only_in_the_14_days_before_an_onset(clean_chiller):
    labels, scored = clean_chiller["labels"][14]
    index = clean_chiller["data"].index
    onsets = [index.searchsorted(o) for o in clean_chiller["events"].onset]
    labels = np.nan_to_num(np.asarray(labels, float))
    expected = np.zeros(len(index))
    for o in onsets:
        expected[max(0, o - 14 * 96): o] = 1
    keep = np.asarray(scored, bool)
    assert (labels[keep] == expected[keep]).all()


# metrics
def test_confusion_metrics_on_a_hand_computed_case():
    import metrics_core as M
    m = M.confusion_metrics(tp=40, fp=10, fn=20, tn=130)
    assert m["accuracy"] == pytest.approx(170 / 200) and m["precision"] == pytest.approx(.8) and m["recall"] == pytest.approx(40 / 60)
    assert m["specificity"] == pytest.approx(130 / 140) and m["fpr"] == pytest.approx(10 / 140) and m["fnr"] == pytest.approx(20 / 60)
    assert m["f1"] == pytest.approx(2 * .8 * (2 / 3) / (.8 + 2 / 3))
    assert m["f2"] == pytest.approx(5 * .8 * (2 / 3) / (4 * .8 + 2 / 3))


def test_window_rows_counts_add_up_and_resample_whole_chillers():
    import metrics_core as M
    r = np.random.default_rng(0)
    cases = []
    for i in range(6):
        y = (r.random(400) < .3).astype(int)
        s = np.clip(y * .3 + r.random(400) * .7, 0, 1)
        cases.append({"chiller": f"C{i}", "group": "g", "y": y, "s": s, "pred": s > .6, "thr": .6})
    row = M.window_rows({}, cases, "t", np.random.default_rng(1))[0]
    assert row["TP"] + row["FP"] + row["FN"] + row["TN"] == row["rows"] == 2400
    assert row["TP"] + row["FN"] == row["positives"]
    assert row["accuracy_lo"] <= row["accuracy"] <= row["accuracy_hi"]


def test_alert_rows_definitions():
    import metrics_core as M
    from phase2 import alerts
    stat = np.zeros((5, len(alerts.STAT)))
    ix = {k: alerts.STAT.index(k) for k in alerts.STAT}
    stat[:, ix["faults"]], stat[:, ix["detected"]], stat[:, ix["early"]] = 10, 8, 4
    stat[:, ix["duplicate"]], stat[:, ix["false"]] = 2, 5
    stat[:, ix["scored_rows"]], stat[:, ix["rows"]], stat[:, ix["alert_rows"]] = 96 * alerts.DAYS_PER_MONTH * 10, 1000, 100
    row = M.alert_rows({}, stat, ["g"] * 5, np.random.default_rng(0))[0]
    assert row["fault_detection"] == pytest.approx(.8) and row["early_warning_ge7d"] == pytest.approx(.4)
    assert row["alert_precision"] == pytest.approx(10 / 15) and row["false_alerts_per_chiller_month"] == pytest.approx(.5)


@pytest.mark.skipif(not (V5_OUT / "parity_check.json").exists(), reason="parity check not run")
def test_v5_metric_code_reproduces_original_numbers():
    report = json.loads((V5_OUT / "parity_check.json").read_text())
    assert report["identical_to_1e-9"] is True


# procedure
def test_holdout_stage_refuses_to_run_without_freeze_file(tmp_path, monkeypatch):
    import fit_score
    monkeypatch.setattr(fit_score, "FREEZE_FILE", tmp_path / "missing.json")
    with pytest.raises(SystemExit):
        fit_score.main("holdout", "A")


@needs_freeze
def test_freeze_file_matches_model_hashes_and_predates_holdout_scores():
    frozen_path = V5_OUT / "frozen" / "frozen_config.json"
    frozen = json.loads(frozen_path.read_text())
    for name, sha in frozen["model_sha256"].items():
        assert hashlib.sha256((V5_OUT / "models" / f"{name}.joblib").read_bytes()).hexdigest() == sha
    for variant in ("A", "B"):
        scores = V5_OUT / "scores" / f"holdout_{variant}.joblib"
        if scores.exists():
            assert scores.stat().st_mtime > frozen_path.stat().st_mtime
    assert frozen["v5_model"] in ("plus_degradation__rf", "plus_v5__rf")
    assert frozen["false_alert_budget_per_chiller_month"] == .5


@needs_freeze
def test_registry_is_append_only_and_keeps_p33_p34():
    inventory = json.loads((V5_OUT / "baseline" / "protected_inventory.json").read_text())
    n = inventory["registry_lines"]["experiments.jsonl"]
    path = ROOT / "phase3" / "registry" / "experiments.jsonl"
    raw_lines = path.read_bytes().splitlines(keepends=True)
    assert len(raw_lines) >= n
    ids = [json.loads(line)["id"] for line in raw_lines[:n]]
    assert "P33" in ids and "P34" in ids
    assert hashlib.sha256(b"".join(raw_lines[:n])).hexdigest() == inventory["files"]["phase3/registry/experiments.jsonl"]["sha256"]


@needs_freeze
def test_required_v5_artifacts_exist():
    required = ["frozen/frozen_config.json", "leakage_report.json", "data_check.json", "parity_check.json", "comparison/comparison_development.csv", "comparison/comparison_holdout.csv",
                "comparison/category_breakdown.csv", "comparison/paired_v5_vs_submitted.csv", "comparison/target_scorecard.csv", "metrics/confusion_matrices.csv"]
    missing = [p for p in required if not (V5_OUT / p).exists()]
    assert not missing, missing
