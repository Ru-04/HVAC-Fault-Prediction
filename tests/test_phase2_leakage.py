"""Phase-2 pipeline tests: labels, splits, fold isolation, fit boundaries, causality, mutation detection, alerts, final-test access."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phase2 import fleet, fleetio as fio, feats, labels, prep, alerts, models
import phase2.leakage_suite as L
import dataset
from evaluation import HORIZON

@pytest.fixture(scope="module")
def pilot():
    return fleet.load_set("pilot", "A", "P0")

def test_label_semantics_match_original_dataset_module():
    d = pd.read_csv(ROOT / "data/processed/hvac_clean.csv", parse_dates=["Timestamp"]).set_index("Timestamp")
    t = dataset.target_table(d, {"all": (d.index[0], d.index[-1] + pd.Timedelta("15min"))})
    lab, sc, _ = labels.label_table(d["Fault"], d["is_gap"].astype(bool), 14, warmup_rows=dataset.WARMUP)
    n = len(d) - HORIZON
    a, b = t["label"].to_numpy()[:n], lab[:n]
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(np.nan_to_num(a), np.nan_to_num(b))
    assert np.array_equal(t["scored"].to_numpy()[:n], sc[:n])

def test_horizon_prevalence_monotone(pilot):
    d = next(iter(pilot.values()))
    shares = [np.nanmean(labels.label_table(d["data"]["Fault"], d["data"]["is_gap"], h)[0]) for h in (3, 7, 14, 30)]
    assert shares == sorted(shares)

def test_cut_points_and_groups_partition():
    assert [pd.Timestamp(c) for c in fleet.CUTS] == sorted(pd.Timestamp(c) for c in fleet.CUTS)
    cids = [f"DEV{i:02d}" for i in range(1, 25)]
    g = fleet.groups(cids)
    assert sorted(sum(g, [])) == cids and all(len(x) == 6 for x in g)

def _small_fold(ch, k):
    old = list(fleet.CUTS); fleet.CUTS[:] = ["2026-05-01", "2026-06-01", "2026-07-01", "2026-08-01"]
    try: return fleet.build_fold(ch, k)
    finally: fleet.CUTS[:] = old

def test_fold_isolation_and_purge(pilot):
    f = _small_fold(pilot, 1)
    assert not set(f["held"]) & set(f["train_chillers"])
    cut = pd.Timestamp("2026-06-01")
    for c in f["train_chillers"]:
        ch = pilot[c]; part = f["train"][f["train"]["_chiller"] == c]
        times = ch["data"].index[part["_pos"].to_numpy()]
        assert (times < cut - pd.Timedelta(days=14)).all()
        for e in ch["events"].itertuples():
            if e.onset >= cut:
                assert not ((times >= e.degradation_start) & (times < cut)).any()          # lifecycle purge

def test_reference_fit_ignores_held_out_chillers(pilot):
    f1 = _small_fold(pilot, 1)
    import copy
    pert = copy.deepcopy(pilot)
    for c in f1["held"]:
        d = pert[c]["data"]; d.iloc[:, :9] = d.iloc[:, :9] * 1.7 + 3
    f2 = _small_fold(pert, 1)
    for k in f1["params"]["coefficients"]:
        assert np.allclose(f1["params"]["coefficients"][k], f2["params"]["coefficients"][k])
    assert f1["params"]["limits"] == f2["params"]["limits"]
    pd.testing.assert_frame_equal(f1["train"].drop(columns=[]), f2["train"])

def test_fleet_features_are_causal(pilot):
    d = next(iter(pilot.values()))["data"].iloc[:9000].copy()
    s = feats.F.physical_signals(d)
    params = feats.fit_reference([s], [np.arange(len(d)) < 5000])
    ok, msg = L.d_causality(lambda x: feats.build(x, params)[0], d, [4000, 7000], seed=1)
    assert ok, msg

def test_mutations_are_caught_on_fleet_features(pilot):
    d = next(iter(pilot.values()))["data"].iloc[:9000].copy()
    s = feats.F.physical_signals(d); params = feats.fit_reference([s], [np.arange(len(d)) < 5000])
    base = lambda x: feats.build(x, params)[0]
    leaky = lambda x: base(x).assign(x=x["Vibration_mm_s"].rolling(96).mean().shift(-96))
    centered = lambda x: base(x).assign(x=x["COP"].rolling(96, center=True, min_periods=1).mean())
    assert L.d_causality(base, d, [4000, 7000])[0]
    assert not L.d_causality(leaky, d, [4000, 7000])[0] and not L.d_causality(centered, d, [4000, 7000])[0]

def test_cleaning_is_causal_and_chiller_local(pilot):
    d = fio.chiller_dirs("pilot", "A")[0]; raw = fio.load_raw(d)
    a = prep.clean(raw, "P2")[0]
    raw2 = raw.copy(); raw2.loc[raw2.index > 30000, "Power_kW"] = raw2.loc[raw2.index > 30000, "Power_kW"] * 3
    b = prep.clean(raw2, "P2")[0]
    t = raw.drop_duplicates("Timestamp").iloc[:29000]["Timestamp"].iloc[-1]
    pd.testing.assert_frame_equal(a.loc[:t - pd.Timedelta(hours=3)], b.loc[:t - pd.Timedelta(hours=3)])

def test_alert_evaluation_counts_and_horizon_semantics():
    n = 96 * 60; fault = np.zeros(n, int); fault[96 * 40:96 * 41] = 1
    score = np.zeros(n, "float32"); score[96 * 30:96 * 36] = 1.0           # alert 10 days before onset
    for h in (14, 7, 3):
        u = alerts.make_unit(0, "X", score.copy(), fault, np.array([96 * 40]), np.zeros(n), np.ones(n, bool), h)
        row = alerts.evaluate_unit(u, 0.5, 4, 24, "none")
        if h == 14: assert row[1] == 1 and row[2] == 1 and row[3] == 0     # 10 d ahead: detected, early (>= 7 d)
        else: assert row[1] == 0 and row[3] >= 1                           # outside a 7 d / 3 d window: false alert
    u = alerts.make_unit(0, "X", np.zeros(n, "float32"), fault, np.array([96 * 40]), np.zeros(n), np.ones(n, bool), 14)
    assert alerts.evaluate_unit(u, 0.5, 4, 24, "none")[:4] == [1, 0, 0, 0]

def test_models_reproducible_given_seed(pilot):
    f = _small_fold(pilot, 1); cols = [c for c in f["train"].columns if not c.startswith("_")][:30]
    for kind, cfg in [("rf", {"depth": 6, "leaf": 100, "trees": 30}), ("xgb", {"depth": 2, "lr": 0.2, "mcw": 5, "trees": 50})]:
        a = models.fit_predict(kind, cfg, f, cols, seed=3, n_jobs=1)[0]; b = models.fit_predict(kind, cfg, f, cols, seed=3, n_jobs=1)[0]
        assert all(np.allclose(x, y, equal_nan=True) for x, y in zip(a, b))

# Files allowed to NAME a sealed set, and what that permits. Run-time refusal is tested in tests/test_phase2_guard.py.
ALLOWED_TO_NAME_SEALED_SETS = {
    "src/generate_fleet.py": "defines the set names; refuses to regenerate a set that is already sealed",
    "src/phase2/sealed.py": "the run-time guard itself",
    "experiments/evaluation/final_test.py": "the only reader; after the freeze and under its own lock",
    "experiments/evaluation/score_set.py": "refuses sealed sets (run() and command line); names final_test.py",
    "experiments/registry/seal_final.py": "one-off structural checks and checksums at creation (already run)",
    "experiments/registry/seal_irregular.py": "the same for the irregular set (already run; refuses a second run)",
    "experiments/registry/preregister_irregular.py": "records the design before the data existed; reads no data",
    "experiments/registry/final_freeze.py": "hashes the seal records; reads no chiller data",
    "experiments/evaluation/make_reports.py": "reads RESULT files of the single run; no chiller loader",
    "experiments/evaluation/make_figures.py": "reads RESULT files of the single run; no chiller loader",
    "experiments/diagnostics/report_rehearsal.py": "copies development-side result files under the sealed names into a temporary folder; no chiller loader",
}


def test_final_test_dataset_untouched_and_not_referenced():
    for record in ("final_seal.json", "final_seal_irregular.json"):
        seal = json.loads((ROOT / "experiments/registry" / record).read_text())
        for rel, h in seal["file_sha256"].items():
            assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    for rel in ("experiments/evaluation/make_reports.py", "experiments/evaluation/make_figures.py", "experiments/diagnostics/report_rehearsal.py"):
        t = (ROOT / rel).read_text(encoding="utf-8")
        assert not any(x in t for x in ("load_set", "load_raw", "chiller_dirs", "fleet_v3", "fleetio")), rel
    allowed = set(ALLOWED_TO_NAME_SEALED_SETS)
    texts = {}
    for base in ("src", "experiments"):
        for p in (ROOT / base).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if rel not in allowed and "leakage_mutations" not in rel and "leakage_suite" not in rel:
                texts[rel] = p.read_text(encoding="utf-8", errors="ignore")
    ok, msg = L.d_final_access(texts)
    assert ok, msg

def test_final_test_script_refuses_without_freeze_file():
    p = ROOT / "experiments/evaluation/final_test.py"
    if p.exists(): assert "final_freeze.json" in p.read_text()
