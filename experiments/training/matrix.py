"""Pre-registered job matrix (docs/improvement/plan.md section 6-7)."""
import itertools, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SETS = ["F0_original70", "F1_raw", "F2_physical", "F3_historical", "F4_residual", "F5_no_capacity_ratio", "F6_no_load", "F7_reduced", "F8_enhanced", "F9_enhanced_no_load"]
DEFAULTS = {"lr": {"C": 0.1, "cw": True}, "rf": {"depth": 10, "leaf": 200, "cw": True, "trees": 200}, "xgb": {"depth": 3, "lr": 0.1, "mcw": 20, "cw": True, "trees": 600}}

def jid(kind, fs, cfg, h):
    return f"{kind}__{fs}__" + "_".join(f"{k}{v}" for k, v in sorted(cfg.items())) + f"__h{h}"

def job(kind, fs, cfg, h=14):
    return {"id": jid(kind, fs, cfg, h), "kind": kind, "fs": fs, "cfg": cfg, "h": h}

def search_space(kind):
    if kind == "lr": return [{"C": c, "cw": cw} for c in (0.01, 0.1, 1.0) for cw in (True, False)][:5]
    if kind == "rf": return [{"depth": d, "leaf": l, "cw": True, "trees": 200} for d in (6, 10, 14) for l in (50, 200, 500)]
    if kind == "xgb": return [{"depth": d, "lr": r, "mcw": m, "cw": True, "trees": 600} for d in (2, 3, 5) for r in (0.03, 0.1) for m in (5, 20)]
    if kind == "lstm": return [{"window_h": w, "units": u, "dropout": dr, "lr": 0.003, "cw": True, "epochs": 12} for w, u, dr in
                               [(24, 16, 0.0), (48, 16, 0.0), (72, 16, 0.0), (48, 32, 0.0), (48, 32, 0.3), (72, 32, 0.3)]]

def stage_jobs(stage, variant):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text()) if (ROOT / "experiments/registry/selection.json").exists() else {}
    if stage == "S0":
        return [job(k, "F0_original70", DEFAULTS[k]) for k in ("lr", "rf", "xgb")]
    if stage == "S1":      # feature-set comparison with default settings
        return [job(k, fs, DEFAULTS[k]) for fs in SETS for k in ("lr", "rf", "xgb")]
    if stage == "S2":      # bounded hyper-parameter search on the feature set chosen from S1
        fs = sel[variant]["featureset"]
        return [job(k, fs, c) for k in ("lr", "rf", "xgb") for c in search_space(k)]
    if stage == "S2W":     # class-weighting dimension that the plan registered for RF/XGB and the first search omitted (same grids, no weighting)
        fs = sel[variant]["featureset"]
        return [job(k, fs, {**c, "cw": False}) for k in ("rf", "xgb") for c in search_space(k)]
    if stage == "S2L":     # LSTM search
        fs = sel[variant]["lstm_featureset"]
        return [job("lstm", fs, c) for c in search_space("lstm")]
    if stage == "S3":      # secondary horizons with the selected configurations
        return [job(k, sel[variant]["featureset"], sel[variant]["best"][k], h) for k in ("lr", "rf", "xgb") for h in (3, 7)] + \
               [job("lstm", sel[variant]["lstm_featureset"], sel[variant]["best"]["lstm"], h) for h in (3, 7) if "lstm" in sel[variant]["best"]]
    if stage == "S4":      # variant-B / reduced re-run: feature sets F0, F5, F6, F8, F9 with defaults
        return [job(k, fs, DEFAULTS[k]) for fs in ("F0_original70", "F5_no_capacity_ratio", "F6_no_load", "F8_enhanced", "F9_enhanced_no_load") for k in ("lr", "rf", "xgb")]
    if stage == "S5":      # preprocessing downstream: fixed XGB
        return [job("xgb", fs, DEFAULTS["xgb"]) for fs in ("F0_original70", "F3_historical", "F8_enhanced")]
    raise ValueError(stage)

def extra_sets(fold, sets, k):
    """F7: reduced subset chosen on THIS fold's training rows only (importance + correlation clustering)."""
    import numpy as np, xgboost as xgb
    tr = fold["train"]; cols = sets["F8_enhanced"]; y = tr["_y14"].to_numpy(); m = ~np.isnan(y)
    X = tr.loc[m, cols].astype("float32"); yy = y[m].astype(int)
    imp = xgb.XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.6, n_jobs=3, random_state=42).fit(X, yy).feature_importances_
    order = [cols[i] for i in np.argsort(-imp)]
    C = X.corr().abs(); keep = []
    for c in order:
        if all(C.at[c, q] <= 0.95 for q in keep): keep.append(c)
        if len(keep) == 25: break
    return {"F7_reduced": keep}
