"""X1: deliberate-defect (mutation) test of the leakage detectors, run on the ORIGINAL pipeline (data v2).
Writes outputs/exp/metrics/x1_leakage_mutations.csv. A defect counts as detected if at least one detector fails on it;
the clean pipeline must pass every detector (no false alarm)."""
import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, joblib
import phase2.leakage_suite as L
from features import build_features, fit_feature_params
from evaluation import onset_positions, future_onset_label, HORIZON

data = pd.read_csv(ROOT / "data/processed/hvac_clean.csv", parse_dates=["Timestamp"]).set_index("Timestamp")
feat_all = pd.read_csv(ROOT / "data/processed/features.csv.gz", index_col=0, parse_dates=True)
N = 26000
data = data.iloc[:N].copy(); data["is_gap"] = data["is_gap"].astype(bool)
params = joblib.load(ROOT / "models/preprocessing.joblib")["features"]
fault = data["Fault"].fillna(0).astype(int).to_numpy()
on = onset_positions(fault)
label = future_onset_label(N, on).astype(float)
scored = np.zeros(N, bool); scored[700:N - HORIZON] = True; scored &= (fault == 0) & ~data["is_gap"].to_numpy()
meta = pd.read_csv(ROOT / "data/metadata/v2/row_scenarios.csv", parse_dates=["Timestamp"]).iloc[:N]
forbidden = {"hidden_degradation": meta["hidden_degradation"].to_numpy(), "phase_fault": (meta["phase"] == "fault").to_numpy(float),
             "scenario_mechanical": meta["scenario"].eq("mechanical").to_numpy(float)}
gaps = np.flatnonzero(data["is_gap"].to_numpy())
inside = gaps[(gaps > 2000) & (gaps < N - 500)]
cuts = [12000, 20000] + [int(g) - 1 for g in inside[:3]] + [int(g) + 1 for g in inside[:6:2]]   # before gaps and inside gaps


def base_build(d):
    return build_features(d, params)[0]

def with_extra(fn):
    def build(d):
        f = base_build(d).copy(); extra = fn(d, f)
        for k, v in extra.items(): f[k] = np.asarray(v, dtype="float32")
        return f
    return build

def future_label(d):
    fa = d["Fault"].fillna(0).astype(int).to_numpy(); return future_onset_label(len(d), onset_positions(fa)).astype(float)

mutations = {
 "M01 future rolling mean (shift -96)": with_extra(lambda d, f: {"x": d["Vibration_mm_s"].rolling(96).mean().shift(-96)}),
 "M02 centered rolling window": with_extra(lambda d, f: {"x": d["COP"].rolling(96, center=True, min_periods=1).mean()}),
 "M03 backward fill of sensor gaps BEFORE features (equivalent mutant: gap rows are blanked afterwards)": lambda d: base_build(d.assign(**{c: d[c].bfill() for c in L.SENSOR_COLS})),
 "M03b backward fill applied to the feature table": lambda d: base_build(d).bfill(),
 "M04 future label written into is_weekend": lambda d: base_build(d).assign(is_weekend=future_label(d)),
 "M05 shifted future label as a new feature": with_extra(lambda d, f: {"x": pd.Series(future_label(d), index=d.index).shift(1)}),
 "M06 hidden degradation used as a feature": with_extra(lambda d, f: {"x": meta["hidden_degradation"].to_numpy()}),
 "M07 fault type from metadata as a feature": with_extra(lambda d, f: {"x": meta["scenario"].eq("mechanical").to_numpy(float)}),
 "M08 days-to-next-onset leaked (rounded)": with_extra(lambda d, f: {"x": np.minimum(pd.Series(np.where(future_label(d) > 0, 1, 0), index=d.index).rolling(8).max().shift(-1).fillna(0), 1)}),
 "M09 trailing mean using the NEXT reading (lead 1 step)": with_extra(lambda d, f: {"x": d["Power_kW"].shift(-1)}),
 "M10 fault flag itself as a feature (current Fault)": with_extra(lambda d, f: {"x": d["Fault"].fillna(0).astype(float)}),
}
rows = []
def evaluate(name, build, fit=None, extra=None):
    out = {"defect": name}
    feats = build(data)
    res = {"D1 causality": L.d_causality(build, data, cuts),
           "D3 label proxy": L.d_label_proxy(feats.iloc[:, :], label, scored),
           "D4 metadata mirror": L.d_metadata(feats, forbidden)}
    res.update(extra or {})
    for k, (ok, msg) in res.items(): out[k] = "DETECTED" if not ok else "-"; out[k + " detail"] = msg
    out["detected_by_any"] = any(not ok for ok, _ in res.values())
    rows.append(out)

evaluate("CLEAN pipeline (must raise no alarm)", base_build)
for name, b in mutations.items(): evaluate(name, b)

# fit / selection / split defects on small synthetic stand-ins of the real functions
train_mask = np.zeros(N, bool); train_mask[:14000] = True
def fit_ok(d, m):
    x = d["COP"].to_numpy(float)[m]; return {"mean": np.nanmean(x), "std": np.nanstd(x)}
def fit_leaky(d, m):
    x = d["COP"].to_numpy(float); return {"mean": np.nanmean(x), "std": np.nanstd(x)}      # M11: uses every row
later = np.arange(16000, N)
rows.append({"defect": "CLEAN fit on training rows only", "D5 fit boundary": "DETECTED" if not L.d_fit_boundary(fit_ok, data, train_mask, later)[0] else "-", "detected_by_any": False})
rows.append({"defect": "M11 preprocessing / reference fitted on all rows (incl. test)", "D5 fit boundary": "DETECTED" if not L.d_fit_boundary(fit_leaky, data, train_mask, later)[0] else "-", "detected_by_any": not L.d_fit_boundary(fit_leaky, data, train_mask, later)[0]})
X = feat_all.iloc[:N].drop(columns=["split", "label", "scored", "Fault"]).fillna(0).to_numpy(); y = np.nan_to_num(feat_all["label"].iloc[:N].to_numpy())
tr, te = np.arange(0, 14000), np.arange(16000, N)
def select_ok(X_, y_, idx): return list(np.argsort(-np.abs([np.corrcoef(X_[idx, j], y_[idx])[0, 1] if X_[idx, j].std() > 0 else 0 for j in range(X_.shape[1])]))[:10])
def select_leaky(X_, y_, idx):
    allr = np.arange(0, N); return list(np.argsort(-np.abs([np.corrcoef(X_[allr, j], y_[allr])[0, 1] if X_[allr, j].std() > 0 else 0 for j in range(X_.shape[1])]))[:10])
for nm, fn in [("CLEAN feature selection on training rows", select_ok), ("M12 feature selection using held-out rows/labels", select_leaky)]:
    ok = L.d_selection_invariance(fn, X, y, tr, te)[0]
    rows.append({"defect": nm, "D10 selection invariance": "-" if ok else "DETECTED", "detected_by_any": (not ok) and nm.startswith("M")})
idx = np.arange(N)
for nm, train_idx in [("CLEAN purge 14 d before validation", np.arange(0, 14000 - HORIZON)), ("M13 no purge before validation (label windows overlap)", np.arange(0, 14000))]:
    ok = L.d_purge(train_idx, np.arange(14000, 16000), HORIZON)[0]
    rows.append({"defect": nm, "D6 purge": "-" if ok else "DETECTED", "detected_by_any": (not ok) and nm.startswith("M")})
lif = [(on[0] - 15 * 96, on[0] + 60)]
part_ok = np.where(np.arange(N) < on[0] - 20 * 96, "train", "val").astype(object); part_ok[on[0] - 20 * 96:] = "val"
part_bad = np.where(np.arange(N) < on[0] - 5 * 96, "train", "val").astype(object)
for nm, part in [("CLEAN episode wholly in one partition", part_ok), ("M14 episode split across train/validation", part_bad)]:
    ok = L.d_lifecycles(lif, part)[0]
    rows.append({"defect": nm, "D7 lifecycle partition": "-" if ok else "DETECTED", "detected_by_any": (not ok) and nm.startswith("M")})
files = {"dev.py": "x=open('data/fleet_v3/development/a.csv')", "bad.py": "x=open('data/fleet_v3/final_test/a.csv')"}
ok = L.d_final_access(files)[0]
rows.append({"defect": "M15 development code reads the sealed final-test data", "D8 final-test access": "-" if ok else "DETECTED", "detected_by_any": not ok})
rows.append({"defect": "CLEAN development code only", "D8 final-test access": "-" if L.d_final_access({"dev.py": files["dev.py"]})[0] else "DETECTED", "detected_by_any": False})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "outputs/exp/metrics/x1_leakage_mutations.csv", index=False)
m = res[res.defect.str.startswith("M")]
print(res[["defect"] + [c for c in res.columns if c.startswith("D") and not c.endswith("detail")] + ["detected_by_any"]].fillna("").to_string())
print(f"defects detected: {int(m.detected_by_any.sum())}/{len(m)}; false alarms on clean variants: {int(res[res.defect.str.startswith('CLEAN')].detected_by_any.sum())}")
