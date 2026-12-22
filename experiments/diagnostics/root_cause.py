"""X1 root-cause diagnostics on the ORIGINAL benchmark (data v2, frozen models). Read-only on all baseline files.
Writes outputs/exp/metrics/x1_*.csv and x1_summary.json. Run: python experiments/diagnostics/root_cause.py
"""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, xgboost as xgb
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from sklearn.model_selection import GroupKFold

OUT = ROOT / "outputs" / "exp" / "metrics"; OUT.mkdir(parents=True, exist_ok=True)
S = {}
fz = json.loads((ROOT / "models" / "frozen.json").read_text())
f = pd.read_csv(ROOT / "data/processed/features.csv.gz", index_col=0, parse_dates=True); f["split"] = f["split"].fillna("")
ev = pd.read_csv(ROOT / "data/metadata/v2/fault_events.csv", parse_dates=["degradation_start", "onset", "fault_end", "recovery_end"])
ev["degradation_days"] = (ev.onset - ev.degradation_start).dt.total_seconds() / 86400
cols = [c for c in f.columns if c not in ("split", "label", "scored", "Fault")]
sc = f[f.scored]

# ---- 1. label structure: degradation vs the 14-day label window
deg = pd.Series(False, index=f.index)
for r in ev.itertuples(): deg[(f.index >= r.degradation_start) & (f.index < r.onset)] = True
rows = []
for s in ["train", "val", "test"]:
    p = sc[sc.split == s]; d = deg.reindex(p.index)
    pos, neg = p.label == 1, p.label == 0
    rows.append(dict(split=s, scored_rows=len(p), positive_share=p.label.mean(),
                     positives_before_any_degradation=1 - d[pos].mean(), negatives_already_degrading_share_of_negatives=d[neg].mean(),
                     degrading_rows_labelled_negative=(d & neg).sum() / max(d.sum(), 1)))
pd.DataFrame(rows).to_csv(OUT / "x1_label_structure.csv", index=False)
evs = ev[["event_id", "type", "degradation_days", "severity", "shape", "residual"]].copy()
evs["split"] = ["train"] * 8 + ["val"] * 3 + ["test"] * 3
evs["days_degradation_labelled_negative"] = (evs.degradation_days - 14).clip(lower=0)
evs["days_label_positive_without_degradation"] = (14 - evs.degradation_days).clip(lower=0)
evs.to_csv(OUT / "x1_events.csv", index=False)

# ---- 2. leave-one-event-out + per-event timeline + seeds-free scores
v = pd.read_csv(ROOT / "outputs/predictions/validation_scores.csv", index_col=0, parse_dates=True)
t = pd.read_csv(ROOT / "outputs/predictions/test_predictions.csv", parse_dates=["timestamp"])
tt = {m: g.set_index("timestamp") for m, g in t.groupby("model")}
sets = {"val": (v.label, v.scored, {"RF": v["rf|all"], "XGB": v["xgb|all"], "LSTM": v["lstm|all"], "output_per_load rule": v["output per load threshold"],
                                     "supply_temp rule": v["supply temperature threshold"], "vibration rule": v["vibration threshold"], "COP rule": v["COP threshold"]}),
        "test": (tt["XGBoost"].label.astype(float), tt["XGBoost"].scored, {"RF": tt["Random Forest"].score, "XGB": tt["XGBoost"].score, "LSTM": tt["LSTM"].score})}
# test baselines from the saved result table are not row scores; recompute from clean data below if needed
loo, tl = [], []
for name, (lab, scored, models) in sets.items():
    idx = lab.index
    E = ev[(ev.onset >= idx[0]) & (ev.onset <= idx[-1] + pd.Timedelta(days=14))]
    for m, s in models.items():
        ok = (scored == 1) & s.notna() & lab.notna()
        full = AP(lab[ok], s[ok]); row = dict(split=name, model=m, ap=full, no_skill=lab[ok].mean())
        for r in E.itertuples():
            drop = (idx >= r.onset - pd.Timedelta(days=14)) & (idx < r.onset + pd.Timedelta(days=3))
            row[f"ap_without_{r.event_id}"] = AP(lab[ok & ~drop], s[ok & ~drop])
        row["loo_range"] = max(abs(row[k] - full) for k in row if k.startswith("ap_without"))
        loo.append(row)
        for r in E.itertuples():
            d = (r.onset - idx).total_seconds() / 86400
            rec = dict(split=name, model=m, event=r.event_id, type=r.type, degradation_days=r.degradation_days)
            for lo, hi in [(0, 3), (3, 7), (7, 11), (11, 14), (14, 21), (21, 30)]:
                mm = ok & (d > lo) & (d <= hi); rec[f"mean_score_{lo}_{hi}d_before_onset"] = s[mm].mean() if mm.sum() else np.nan
            tl.append(rec)
pd.DataFrame(loo).to_csv(OUT / "x1_leave_one_event_out.csv", index=False)
pd.DataFrame(tl).to_csv(OUT / "x1_score_by_days_to_onset.csv", index=False)

# ---- 3. overfitting (in-sample), seeds
from modeling import load_model
fit = []
for kind in ["rf", "xgb"]:
    m = load_model(kind, "all"); c = fz["approaches"][f"{kind}|all"]["features"]
    for s in ["train", "val", "test"]:
        d = sc[sc.split == s]; p = m.predict_proba(d[c])[:, 1]
        fit.append(dict(model=kind, split=s, ap=AP(d.label, p), auc=AUC(d.label, p), no_skill=d.label.mean(), rows=len(d)))
pd.DataFrame(fit).to_csv(OUT / "x1_in_vs_out_of_sample.csv", index=False)
tr, va, te = [sc[sc.split == s] for s in ["train", "val", "test"]]
seeds = []
for seed in [42, 1, 2, 3, 4]:
    c = fz["approaches"]["rf|all"]["features"]
    m = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=3, random_state=seed, max_depth=10, min_samples_leaf=200, class_weight="balanced_subsample").fit(tr[c], tr.label)
    seeds.append(dict(model="rf", seed=seed, val_ap=AP(va.label, m.predict_proba(va[c])[:, 1]), test_ap=AP(te.label, m.predict_proba(te[c])[:, 1])))
    c = fz["approaches"]["xgb|all"]["features"]; w = (tr.label == 0).sum() / (tr.label == 1).sum()
    m = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0, max_depth=3, min_child_weight=5, scale_pos_weight=w,
                          eval_metric="aucpr", early_stopping_rounds=100, n_jobs=3, random_state=seed)
    m.fit(tr[c], tr.label, eval_set=[(va[c], va.label)], verbose=False)
    seeds.append(dict(model="xgb", seed=seed, val_ap=AP(va.label, m.predict_proba(va[c])[:, 1]), test_ap=AP(te.label, m.predict_proba(te[c])[:, 1])))
pd.DataFrame(seeds).to_csv(OUT / "x1_seed_variance.csv", index=False)

# ---- 4. distribution shift on healthy rows (KS) + BLOCKED adversarial validation (14-day blocks, GroupKFold)
dg = pd.Series(False, index=f.index)
for r in ev.itertuples(): dg[(f.index >= r.degradation_start - pd.Timedelta(days=1)) & (f.index < r.onset)] = True
h = sc[(sc.label == 0) & ~dg.reindex(sc.index)]
clean = pd.read_csv(ROOT / "data/processed/hvac_clean.csv", index_col=0, parse_dates=True)
env = clean.loc[h.index].groupby(h.split)[["Outdoor_Temp_C", "Humidity_%", "Chiller_Load_%", "COP", "Vibration_mm_s", "Supply_Air_Temp_C"]].mean()
env.to_csv(OUT / "x1_healthy_environment_by_split.csv")
ks = []
for c in cols:
    a, b, d = [h[h.split == s][c].dropna() for s in ["train", "val", "test"]]
    if a.std() > 0: ks.append(dict(feature=c, ks_train_val=ks_2samp(a, b).statistic, ks_train_test=ks_2samp(a, d).statistic, ks_val_test=ks_2samp(b, d).statistic))
ks = pd.DataFrame(ks).sort_values("ks_train_test", ascending=False); ks.to_csv(OUT / "x1_feature_shift_ks.csv", index=False)
def adv(a, b):
    X = pd.concat([h[h.split == a][cols], h[h.split == b][cols]]).fillna(0)
    y = np.r_[np.zeros((h.split == a).sum()), np.ones((h.split == b).sum())]
    blocks = (X.index.dayofyear // 14).to_numpy() + 1000 * (X.index.year.to_numpy() - 2026)
    p = np.zeros(len(y))
    for i, j in GroupKFold(5).split(X, y, blocks):
        if len(np.unique(y[i])) < 2: continue
        p[j] = RandomForestClassifier(100, max_depth=8, n_jobs=3, random_state=0).fit(X.iloc[i], y[i]).predict_proba(X.iloc[j])[:, 1]
    return AUC(y, p)
S["blocked_adversarial_auc"] = {k: adv(*k.split("_vs_")) for k in ["train_vs_val", "train_vs_test", "val_vs_test"]}

# ---- 5. shortcut audit: output_per_load vs the generator's available capacity
phys = pd.read_csv(ROOT / "data/raw/v2/hvac_raw.csv", parse_dates=["Timestamp"])  # raw only: capacity is not stored; use algebra + noise propagation
s = clean.dropna(subset=["Power_kW", "COP", "Chiller_Load_%"]); s = s[s["Chiller_Load_%"] > 20]
opl = s["Power_kW"] * s["COP"] / s["Chiller_Load_%"]
S["output_per_load"] = {"identity": "Power*COP/Load == cooling_kw/load == available capacity/100 (src/generate_data.py:360-367)",
                         "healthy_cv_of_output_per_load": float((opl.std() / opl.mean())),
                         "single_feature_auc_test_scored": {k: float(AUC(te.label, te[k].fillna(te[k].median()))) for k in ["output_per_load", "output_per_load_mean_24h", "vibration_mean_24h", "cop_dev_mean_24h", "supply_dev_mean_24h"]},
                         "single_feature_auc_val_scored": {k: float(AUC(va.label, va[k].fillna(va[k].median()))) for k in ["output_per_load", "output_per_load_mean_24h", "vibration_mean_24h", "cop_dev_mean_24h", "supply_dev_mean_24h"]}}
# ---- 6. horizon prevalence including the corrected 30-day figure
hp = []
for hz in [3, 7, 14, 30]:
    row = dict(horizon_days=hz)
    for s_ in ["train", "val", "test"]:
        p = sc[sc.split == s_]; pos = np.zeros(len(p), bool)
        for o in ev.onset: pos |= (p.index < o) & (p.index >= o - pd.Timedelta(days=hz))
        row[f"{s_}_positive_share"] = pos.mean()
    hp.append(row)
pd.DataFrame(hp).to_csv(OUT / "x1_horizon_prevalence_existing_rows.csv", index=False)
S["note_30d"] = "On the existing scored rows a 30-day window labels ~83% (train) and ~98% (val, test) positive; the earlier '~80%' statement was wrong for val/test."
(OUT / "x1_summary.json").write_text(json.dumps(S, indent=1, default=float))
print(json.dumps(S, indent=1, default=float)[:1800])
