"""Phase-2 generator tests: reproducibility, isolation, lifecycles, physics, load variants, metadata, corruption log."""
import hashlib, sys, json
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import generate_fleet as gf
from phase2 import fleetio as fio

MASTER = gf.RANGES["seeds"]["master_pilot"]

@pytest.fixture(scope="module")
def tmp_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("fleet")
    infos = [gf.generate_chiller(("pilot", i, v, 12, str(out), "standard", MASTER)) for i in (0, 1) for v in ("A", "B")]
    return out, infos

def folder(out, i, v): return Path(out) / "pilot" / f"variant_{v}" / f"PIL{i + 1:02d}"

def test_reproducible_against_stored_pilot(tmp_out):
    out, _ = tmp_out
    for i in (0, 1):
        stored = fio.info(ROOT / "data/fleet_v3/pilot/variant_A" / f"PIL{i + 1:02d}")
        assert stored["raw_sha256"] == hashlib.sha256((folder(out, i, "A") / "raw.csv.gz").read_bytes()).hexdigest()

def test_chiller_streams_independent_of_fleet_size():
    assert gf.chiller_seed(MASTER, 0) == gf.chiller_seed(MASTER, 0)
    seeds = [gf.chiller_seed(MASTER, i) for i in range(8)]
    assert len(set(seeds)) == 8
    assert not set(seeds) & {gf.chiller_seed(gf.RANGES["seeds"]["master_development"], i) for i in range(24)}
    assert not set(seeds) & {gf.chiller_seed(gf.RANGES["seeds"]["master_final_test"], i) for i in range(8)}

def test_unique_ids_and_different_data(tmp_out):
    out, infos = tmp_out
    a = pd.read_csv(folder(out, 0, "A") / "raw.csv.gz"); b = pd.read_csv(folder(out, 1, "A") / "raw.csv.gz")
    assert infos[0]["chiller_id"] != infos[2]["chiller_id"]
    assert not np.allclose(a["Power_kW"].iloc[:500].fillna(0), b["Power_kW"].iloc[:500].fillna(0))

def test_timestamp_frequency_and_range(tmp_out):
    out, _ = tmp_out
    t = pd.to_datetime(pd.read_csv(folder(out, 0, "A") / "raw.csv.gz")["Timestamp"]).drop_duplicates()
    assert t.is_monotonic_increasing and t.iloc[0] == pd.Timestamp("2026-01-01 00:00")
    assert set(t.diff().dropna().unique()) <= {pd.Timedelta("15min"), pd.Timedelta("30min"), pd.Timedelta("45min"), pd.Timedelta("1h"), pd.Timedelta("2h"), pd.Timedelta("8h"), pd.Timedelta("48h")} or (t.diff().dropna() % pd.Timedelta("15min") == pd.Timedelta(0)).all()

def test_fault_lifecycle_correct(tmp_out):
    out, _ = tmp_out
    f = folder(out, 0, "A"); raw = fio.load_raw(f).drop_duplicates("Timestamp").set_index("Timestamp")
    ev = fio.meta(f, "fault_events.csv").sort_values("onset")
    assert (ev.degradation_start.iloc[1:].to_numpy() >= ev.recovery_end.iloc[:-1].to_numpy()).all()       # no overlap
    assert (ev.onset.diff().dropna().dt.total_seconds() / 86400 >= 20).all()
    for e in ev.itertuples():
        seg = raw.loc[e.onset:e.fault_end - pd.Timedelta("15min"), "Fault"].dropna()
        assert (seg == 1).all()
        assert raw.loc[e.degradation_start:e.onset - pd.Timedelta("15min"), "Fault"].dropna().eq(0).all()
    assert 5 <= ((ev.onset - ev.degradation_start).dt.days).min() and ((ev.onset - ev.degradation_start).dt.days).max() <= 35
    assert ev.severity.between(0.4, 1.0).all()

def test_physics_identities_and_limits(tmp_out):
    out, _ = tmp_out
    ph = pd.read_csv(folder(out, 0, "A") / "metadata/physics_truth.csv.gz")
    assert np.allclose(ph["Power_kW"] * ph["COP"], ph["cooling_kw"], rtol=1e-3)
    assert (ph["cooling_kw"] <= ph["capacity_kw"] * 1.0001).all()
    assert ph["Chiller_Load_%"].between(0, 100.0001).all() and (ph["Power_kW"] > 0).all() and (ph["Vibration_mm_s"] > 0).all()
    assert ph["COP"].between(1.5, 9).all()

def test_variants_differ_only_in_reported_load(tmp_out):
    out, _ = tmp_out
    a = pd.read_csv(folder(out, 0, "A") / "raw.csv.gz"); b = pd.read_csv(folder(out, 0, "B") / "raw.csv.gz")
    cols = [c for c in a.columns if c != "Chiller_Load_%"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert not a["Chiller_Load_%"].equals(b["Chiller_Load_%"])
    ph = pd.read_csv(folder(out, 0, "B") / "metadata/physics_truth.csv.gz")                        # true internal load unchanged
    phA = pd.read_csv(folder(out, 0, "A") / "metadata/physics_truth.csv.gz")
    assert np.allclose(ph["Power_kW"], phA["Power_kW"]) and np.allclose(ph["COP"], phA["COP"])
    cfg = json.loads((folder(out, 0, "B") / "config.json").read_text())
    rated = cfg["chiller"]["rated_capacity_kw"]
    assert np.allclose(ph["Chiller_Load_%"], 100 * ph["cooling_kw"] / rated, rtol=1e-3, atol=1e-3)

def test_metadata_and_corruption_log(tmp_out):
    out, infos = tmp_out
    f = folder(out, 0, "A"); log = fio.meta(f, "corruption_log.csv"); info = fio.info(f)
    assert info["fault_events"] == len(fio.meta(f, "fault_events.csv"))
    assert {"frozen", "outlier", "invalid", "missing", "gap", "duplicate_exact", "duplicate_conflicting"} <= set(log["issue"].unique())
    raw = fio.load_raw(f)
    assert raw["Timestamp"].duplicated().sum() == (log["issue"].str.startswith("duplicate")).sum()
    assert info["config_sha256"] == hashlib.sha256(json.dumps(json.loads((f / "config.json").read_text()), sort_keys=True).encode()).hexdigest()

def test_parameters_inside_approved_ranges(tmp_out):
    _, infos = tmp_out
    R = gf.R
    for i in infos:
        p = i["params"]
        assert R["rated_capacity_kw"]["range"][0] <= p["rated_capacity_kw"] <= R["rated_capacity_kw"]["range"][1]
        assert R["cop_reference"]["range"][0] <= p["cop_reference"] <= R["cop_reference"]["range"][1]
        assert abs(p["efficiency_offset"]) <= 0.08 and abs(p["baseline_vibration_offset"]) <= 0.15 and abs(p["weather_offset_c"]) <= 3
        assert all(0.7 <= v <= 1.5 for v in p["noise_factor"].values())

def test_random_schedule_is_not_regular():
    gaps = []
    for i in range(6):
        ev = fio.meta(ROOT / "data/fleet_v3/pilot/variant_A" / f"PIL{i + 1:02d}", "fault_events.csv")
        gaps += list(ev.onset.diff().dropna().dt.days)
    assert np.std(gaps) > 8 and min(gaps) >= 20
