"""P07b: extended physics features (p_), composite degradation indicators (i_) and fold-isolated feature selection.
   python phase3/src/p07b_physics.py A | detect A | decide
Every value at time t uses readings and the observed Fault flag up to t. Expectations are fitted on each chiller's first 30 days.
  plus_physics      Phase 2 features + windows 1 h - 14 d on vibration, thermal and efficiency residuals
  plus_indicators   Phase 2 features + CUSUM, change detection, trend agreement, correlation change, multivariate distance, composites
  selected60        60 columns chosen inside each fold from Phase 2 + physics + indicators + own-recent-behaviour (training rows only:
                    gradient-boosting importance, then drop correlations above .95)
`detect` compares each indicator with healthy weeks at 3, 7 and 14 days before onset (single-statistic separability)."""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import p3common as C
import p3run, p3features
import features as F
from dataset import window_count
from phase2 import feats, models

DAY = 96
KINDS = ("rf", "xgb", "lr")


def commissioning(data):
    s = F.physical_signals(data)
    comm = np.zeros(len(data), bool); comm[: 30 * DAY] = True
    comm &= (data["Fault"].fillna(0).to_numpy() == 0) & ~data["is_gap"].to_numpy() & (data["n_imputed"].to_numpy() == 0)

    def residual(target, with_load):
        x = F.design(s, with_load); y = s[target].to_numpy(float)
        ok = comm & np.isfinite(y) & np.isfinite(x).all(axis=1)
        return pd.Series(y - x @ np.linalg.lstsq(x[ok], y[ok], rcond=None)[0], index=s.index)

    r = {"vib": residual("vibration", True), "supply": residual("supply_temp", True), "cooling_dt": residual("cooling_dt", True),
         "cop": residual("cop", True), "power": residual("power", True), "ppl": residual("power_per_load", False), "indoor": residual("indoor_temp", False),
         "oi_dt": residual("outdoor_indoor_dt", False)}
    scale = {k: max(float(1.4826 * (v[comm] - v[comm].median()).abs().median()), 1e-6) for k, v in r.items()}
    return s, comm, {k: v / scale[k] for k, v in r.items()}


def physics_features(data):
    s, comm, r = commissioning(data)
    w = lambda x, hours: x.rolling(max(int(hours * 4), 2), min_periods=max(int(hours * 2), 2))
    out = {}
    vib = s["vibration"] - s["vibration"][comm].median()
    for hours, label in ((6, "6h"), (24, "24h"), (72, "72h"), (168, "7d")):
        out[f"p_vib_max_{label}"] = w(vib, hours).max()
    for hours, label in ((1, "1h"), (12, "12h"), (48, "48h"), (336, "14d")):
        out[f"p_vib_std_{label}"] = w(r["vib"], hours).std()
    for name, windows in (("vib", ((24, "24h"), (168, "7d"), (336, "14d"))), ("supply", ((12, "12h"), (48, "48h"), (336, "14d"))),
                          ("cooling_dt", ((6, "6h"), (24, "24h"), (168, "7d"))), ("cop", ((12, "12h"), (48, "48h"), (336, "14d"))),
                          ("ppl", ((24, "24h"), (168, "7d"))), ("oi_dt", ((24, "24h"),))):
        for hours, label in windows:
            out[f"p_{name}_resid_{label}"] = w(r[name], hours).mean()
    out["p_vib_slope_14d"] = F.rolling_slope(r["vib"], 14)
    for name in ("vib", "supply", "cop"):
        sign = -1 if name == "cop" else 1
        level = np.nanquantile(sign * r[name][comm], .95)
        above = (sign * r[name] > level).astype(float).where(r[name].notna())
        out[f"p_{name}_abnormal_share_14d"] = w(above, 336).mean()
    out["p_power_excess_sum_14d"] = w(r["power"].clip(lower=-5, upper=5), 336).sum() / DAY
    out["p_cop_variance_ratio"] = w(r["cop"], 72).std() / w(r["cop"], 336).std()
    for name in ("vib", "cop", "supply"):
        for halflife, label in ((.25, "6h"), (1, "24h"), (7, "7d")):
            out[f"p_{name}_ewma_{label}"] = r[name].ewm(halflife=halflife * DAY, adjust=False, min_periods=4).mean()
    X = pd.DataFrame(out, index=data.index).replace([np.inf, -np.inf], np.nan).astype("float32")
    X[data["is_gap"]] = np.nan
    return X


def page_hinkley(x, delta=.5, cap=200.0, alarm=8.0):
    """Causal change detector on hourly values: statistic and hours since it last exceeded the alarm level (cap 336)."""
    stat = np.zeros(len(x)); since = np.full(len(x), 336.0); s = 0.0; last = None
    for i, v in enumerate(x):
        if v == v:
            s = min(cap, max(0.0, s + v - delta))
        stat[i] = s
        if s > alarm:
            last = i
        if last is not None:
            since[i] = min(i - last, 336)
    return stat, since


def indicators(data):
    z = p3features.recent_z(data)
    s, comm, r = commissioning(data)
    out = {}
    # multivariate distance of the 24 h commissioning residual vector from its commissioning distribution
    M = pd.DataFrame({k: F.rolling(r[k], 1).mean() for k in ("vib", "supply", "cop", "power", "indoor", "cooling_dt")}, index=data.index)
    base = M[comm].dropna()
    mean = base.mean().to_numpy(); cov = np.cov(base.to_numpy().T)
    cov = .8 * cov + .2 * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(mean))
    inv = np.linalg.inv(cov)
    d = M.to_numpy() - mean
    dist = pd.Series(np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d)), index=data.index)
    out["i_mahalanobis"] = dist
    out["i_mahalanobis_7d"] = F.rolling(dist, 7).mean()
    hourly = {k: F.rolling(z[k], .25).mean().iloc[::4] for k in p3features.CORE}
    total_cusum = 0; since_min = 336.0; stat_max = 0
    for k, h in hourly.items():
        stat, since = page_hinkley(h.to_numpy())
        total_cusum = total_cusum + stat; since_min = np.minimum(since_min, since); stat_max = np.maximum(stat_max, stat)
    idx = next(iter(hourly.values())).index
    full = lambda v: pd.Series(v, index=idx).reindex(data.index, method="ffill")
    out["i_change_sum"] = full(total_cusum); out["i_change_max"] = full(stat_max); out["i_hours_since_change"] = full(since_min)
    agree = 0
    for k in p3features.CORE:
        m = F.rolling(z[k], 1).mean()
        agree = agree + ((m - m.shift(DAY) > 0) & (m - m.shift(3 * DAY) > 0) & (m - m.shift(7 * DAY) > 0)).astype(float)
    out["i_trend_agreement"] = agree
    for k in ("power", "supply", "vib"):
        corr = r[k].rolling(7 * DAY, min_periods=2 * DAY).corr(s["load"])
        out[f"i_corr_{k}_load_change"] = corr - np.corrcoef(*np.vstack([r[k][comm].fillna(0), s["load"][comm].fillna(s["load"][comm].median())]))[0, 1]
    above = pd.DataFrame({k: (F.rolling(z[k], .25).mean() > 1).astype(float) for k in p3features.CORE}, index=data.index)
    out["i_persistence_72h"] = F.rolling(above.mean(axis=1), 3).mean()
    for name, parts in (("mechanical", ("vib_level", "vib_variability")), ("thermal", ("supply_warm", "indoor_warm")), ("efficiency", ("efficiency_loss", "capacity_drop"))):
        out[f"i_composite_{name}"] = F.rolling(z[list(parts)].mean(axis=1), 1).mean()
    X = pd.DataFrame(out, index=data.index).replace([np.inf, -np.inf], np.nan).astype("float32")
    X[data["is_gap"]] = np.nan
    return X


def extras(variant):
    path = C.out_dir("cache") / f"physics_{variant}.joblib"
    if path.exists():
        return joblib.load(path)
    chillers = C.fleet.load_set("development", variant, "P0")
    out = {c: pd.concat([physics_features(ch["data"]), indicators(ch["data"])], axis=1) for c, ch in sorted(chillers.items())}
    joblib.dump(out, path, compress=3)
    return out


def select(fold, cols, keep=60):
    """Chosen on this fold's training rows only."""
    import xgboost as xgb
    tr = fold["train"]; y = tr["_y14"].to_numpy(); m = ~np.isnan(y)
    X = tr.loc[m, cols].astype("float32")
    imp = xgb.XGBClassifier(n_estimators=150, max_depth=3, learning_rate=.1, subsample=.8, colsample_bytree=.6, n_jobs=2, random_state=42).fit(X, y[m].astype(int)).feature_importances_
    order = [cols[i] for i in np.argsort(-imp)]
    corr = X.iloc[::4].corr().abs()
    chosen = []
    for c in order:
        if all(not corr.at[c, q] > .95 for q in chosen):
            chosen.append(c)
        if len(chosen) == keep:
            break
    return chosen


def main(variant):
    out = C.out_dir("p07b")
    both = extras(variant)
    recent = p3features.extras("development", variant, C.fleet.load_set("development", variant, "P0"))
    names = [f"{s}__{k}" for s in ("plus_physics", "plus_indicators", "selected60") for k in KINDS]
    for k in C.FOLDS:
        todo = [n for n in names if not (p3run.oof_path(variant, n) / f"fold{k}.joblib").exists()]
        if not todo:
            continue
        fold = p3features.augment(p3features.augment(C.fleet.get_fold("development", variant, "P0", k), both), recent)
        base = p3run.feature_groups(fold)["base"]
        p = [c for c in fold["train"].columns if c.startswith("p_")]; i = [c for c in fold["train"].columns if c.startswith("i_")]
        r = [c for c in fold["train"].columns if c.startswith("r_")]
        sets = {"plus_physics": base + p, "plus_indicators": base + i, "selected60": select(fold, list(dict.fromkeys(base + p + i + r)))}
        (out / f"selected_{variant}_fold{k}.txt").write_text("\n".join(sets["selected60"]))
        for n in todo:
            s, kind = n.split("__")
            model, _ = models.fit_model(kind, C.SELECTION[variant]["best"][kind], fold, sets[s], h=14, seed=42, n_jobs=2)
            joblib.dump(model.predict_items(fold["val"]), p3run.oof_path(variant, n) / f"fold{k}.joblib", compress=3)
            if kind == "rf" and s == "selected60":
                pd.DataFrame({"feature": sets[s], "importance": model.model.feature_importances_}).to_csv(out / f"importance_{variant}_fold{k}.csv", index=False)
        print(variant, "fold", k, "done", flush=True)
    rows = []
    for kind in KINDS:
        rows += p3run.evaluate(variant, f"control__{kind}", C.scores(variant, kind))
        for s in ("plus_physics", "plus_indicators", "selected60"):
            rows += p3run.evaluate(variant, f"{s}__{kind}", p3run.load(variant, f"{s}__{kind}"))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
    print("scored", flush=True)


def detect(variant):
    """Window separability of each indicator, same weeks and episodes as P03."""
    out = C.out_dir("p07b")
    chillers = C.fleet.load_set("development", variant, "P0")
    both = extras(variant)
    healthy, events = [], []
    for cid, ch in sorted(chillers.items()):
        data, ev = ch["data"], ch["events"]
        X = both[cid][[c for c in both[cid].columns if c.startswith("i_") and c != "i_hours_since_change"]].copy()
        X["i_hours_since_change"] = -both[cid]["i_hours_since_change"]        # larger = more recent change
        A = X.to_numpy(); idx = data.index; n = len(idx)
        busy = np.zeros(n, bool)
        for e in ev.itertuples():
            busy |= np.asarray((idx >= min(e.degradation_start, e.onset - pd.Timedelta(days=14))) & (idx < e.recovery_end + pd.Timedelta(days=7)))
        for lo in range(70 * DAY, n - 7 * DAY + 1, 7 * DAY):
            hi = lo + 7 * DAY
            if not busy[lo:hi].any() and data["is_gap"].to_numpy()[lo:hi].mean() <= .2:
                healthy.append({"cid": cid, **dict(zip(X.columns, np.nanmax(A[lo:hi], axis=0)))})
        for e in ev.itertuples():
            o = int(np.searchsorted(idx, e.onset))
            if o - 21 * DAY < 70 * DAY or o >= n:
                continue
            for lead in (14, 7, 3):
                hi = o - lead * DAY
                events.append({"cid": cid, "event": e.event_id, "type": e.type, "lead_days": lead, **dict(zip(X.columns, np.nanmax(A[hi - 7 * DAY: hi], axis=0)))})
    H, E = pd.DataFrame(healthy), pd.DataFrame(events)
    H.to_csv(out / f"indicator_healthy_{variant}.csv", index=False); E.to_csv(out / f"indicator_events_{variant}.csv", index=False)
    rows = []
    for name in [c for c in H.columns if c.startswith("i_")]:
        for lead in (14, 7, 3):
            for typ in ("all", "mechanical", "heat_transfer", "cooling"):
                pos = E[(E.lead_days == lead) & ((E.type == typ) | (typ == "all"))][name].dropna(); neg = H[name].dropna()
                rows.append({"variant": variant, "indicator": name, "lead_days": lead, "type": typ, "auc": roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]),
                             "detected_at_5pct_false_weeks": float((pos > np.quantile(neg, .95)).mean())})
    pd.DataFrame(rows).to_csv(out / f"indicator_auc_{variant}.csv", index=False)
    print("detect done", flush=True)


def decide():
    out = C.out_dir("p07b")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB"])
    rows = []
    for s in ("plus_physics", "plus_indicators", "selected60"):
        for k in KINDS:
            detail, kept = p3run.compare(t, f"control__{k}", f"{s}__{k}")
            rows += [{"experiment": "P07b", "change": s, "model": k, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "decide":
        decide()
    elif sys.argv[1] == "detect":
        detect(sys.argv[2])
    else:
        main(sys.argv[1])
