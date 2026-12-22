"""Fleet features: the ORIGINAL 70 features (src/features.py, unchanged) with a healthy reference pooled over the TRAINING
chillers/period, plus ENHANCED per-chiller commissioning-reference features (prefix c_). Feature sets for the ablations."""
import numpy as np, pandas as pd
import features as F
from evaluation import STEPS_PER_DAY
from dataset import window_count

DAY = STEPS_PER_DAY
CAL = 30 * DAY

def healthy_mask(data, label14, scored_base, time_ok):
    """Healthy training rows: scored, label 0, no fault in the past 2 days, no filled value, inside the training period."""
    recent = window_count(data["Fault"].fillna(0).astype(int).to_numpy(), behind=2 * DAY) > 0
    return scored_base & (label14 == 0) & ~recent & (data["n_imputed"].to_numpy() == 0) & time_ok

def fit_reference(signals_list, masks):
    """Pooled least-squares expectation + abnormality limits from healthy rows of several chillers."""
    coef = {}
    for name, (sig, with_load) in F.EXPECTATIONS.items():
        xs, ys = [], []
        for s, m in zip(signals_list, masks):
            x, y = F.design(s, with_load)[m], s[sig].to_numpy(dtype=float)[m]
            ok = ~np.isnan(y) & ~np.isnan(x).any(axis=1)
            xs.append(x[ok]); ys.append(y[ok])
        coef[name] = np.linalg.lstsq(np.vstack(xs), np.concatenate(ys), rcond=None)[0]
    devs = [F.deviations(s, coef) for s in signals_list]
    limits = {}
    for name, (source, direction) in F.ABNORMAL.items():
        vals = np.concatenate([direction * d[source].to_numpy()[m] for d, m in zip(devs, masks)])
        limits[name] = float(np.nanquantile(vals, 0.95))
    return {"coefficients": coef, "limits": limits, "healthy_rows": int(sum(m.sum() for m in masks))}

def commissioning_reference(data):
    """Per-chiller reference from its own first 30 days (causal self-calibration; observed Fault history only)."""
    s = F.physical_signals(data)
    n = min(CAL, len(data))
    recent = window_count(data["Fault"].fillna(0).astype(int).to_numpy(), behind=2 * DAY) > 0
    m = np.zeros(len(data), bool); m[:n] = True
    m &= (data["Fault"].fillna(0).to_numpy() == 0) & ~recent & (data["n_imputed"].to_numpy() == 0) & ~data["is_gap"].to_numpy()
    return fit_reference([s], [m]), s

def enhanced(data):
    """~39 compact features from the per-chiller commissioning reference. Every window is trailing."""
    params, s = commissioning_reference(data)
    dev = F.deviations(s, params["coefficients"])
    cols, rows = {}, []
    def add(name, v, group, calc, window, tags=""):
        cols[name] = v; rows.append({"feature": name, "group": group, "calculation": calc, "meaning": "deviation from this chiller's own commissioning baseline",
                                      "window": window, "tags": tags, "expected_contribution": "chiller-relative degradation", "limitation": "baseline = first 30 days; assumes they are healthy"})
    key = {"c_cop_dev": ("cop_dev", ""), "c_vib_dev": ("vibration_dev", ""), "c_supply_dev": ("supply_dev", ""),
           "c_indoor_dev": ("indoor_dev", ""), "c_cop_load_resid": ("cop_load_resid", "load"), "c_power_load_resid": ("power_load_resid", "load")}
    sig = {}
    for name, (src, tag) in key.items():
        sig[name] = dev[src]; add(name, dev[src], "comm_resid", f"{src} vs commissioning-fitted expectation", "current", tag)
    for name in ["c_cop_dev", "c_vib_dev", "c_supply_dev", "c_cop_load_resid", "c_power_load_resid"]:
        tag = key[name][1]
        add(f"{name}_mean_24h", F.rolling(sig[name], 1).mean(), "comm_hist", "mean 24 h", "24 h", tag)
        add(f"{name}_mean_7d", F.rolling(sig[name], 7).mean(), "comm_hist", "mean 7 d", "7 d", tag)
    for name in ["c_cop_dev", "c_vib_dev", "c_supply_dev", "c_cop_load_resid"]:
        tag = key[name][1]
        add(f"{name}_slope_3d", F.rolling_slope(sig[name], 3), "comm_hist", "LS slope per day, 3 d", "3 d", tag)
        for label, span in [("6h", 24), ("48h", 192)]:
            add(f"{name}_ewma_{label}", sig[name].ewm(span=span, adjust=False, min_periods=span // 2).mean(), "comm_ewma", f"EWMA span {label}", label, tag)
    for name in ["c_cop_dev", "c_vib_dev", "c_supply_dev"]:
        add(f"{name}_24h_minus_7d", F.rolling(sig[name], 1).mean() - F.rolling(sig[name], 7).mean(), "comm_hist", "24 h mean - 7 d mean", "7 d")
    for name, direction in [("c_cop_dev", -1), ("c_vib_dev", 1), ("c_supply_dev", 1)]:
        cal = direction * sig[name].iloc[:CAL]
        limit = float(np.nanquantile(cal, 0.95)); flag = (direction * sig[name] > limit).astype(float).where(sig[name].notna())
        add(f"{name}_share_3d", F.rolling(flag, 3).mean(), "comm_persist", "share of 3 d beyond commissioning 95th pct", "3 d")
        run = flag.fillna(0).astype(int); grp = (run == 0).cumsum()
        add(f"{name}_abnormal_hours", np.minimum(run.groupby(grp).cumsum() / 4.0, 72.0), "comm_persist", "consecutive abnormal hours (cap 72)", "72 h")
    for name in ["c_cop_dev", "c_vib_dev"]:
        e = cols[f"{name}_ewma_48h"]
        add(f"{name}_ewma_change_3d", e - e.shift(3 * DAY), "comm_hist", "EWMA(48 h) minus 3 days earlier", "3 d")
    out = pd.DataFrame(cols, index=data.index).astype("float32"); out[data["is_gap"]] = np.nan
    return out, pd.DataFrame(rows)

def build(data, pooled_params):
    """(features F0 + enhanced, dictionary with group/tags)."""
    f0, d0 = F.build_features(data, pooled_params)
    ex, dx = enhanced(data)
    extra_q = [c for c in ("n_missing_6h", "since_last_imputed_h") if c in data.columns]
    for c in extra_q:
        ex[c] = data[c].astype("float32").to_numpy()
    dq = pd.DataFrame([{"feature": c, "group": "quality_ext", "tags": "", "calculation": c, "meaning": "missingness indicator", "window": "", "expected_contribution": "", "limitation": ""} for c in extra_q])
    return pd.concat([f0, ex], axis=1), pd.concat([d0.assign(origin="F0"), dx.assign(origin="enh"), dq.assign(origin="enh")], ignore_index=True)

def feature_sets(dic):
    g = dic.set_index("feature")
    tags = g["tags"].fillna("")
    f0 = list(dic.loc[dic.origin == "F0", "feature"]); enh = list(dic.loc[dic.origin == "enh", "feature"])
    grp = lambda *names: [f for f in f0 if g.at[f, "group"] in names]
    cap = lambda f: "capacity_ratio" in tags[f].split(); load = lambda f: "load" in tags[f].split()
    resid_like = [f for f in f0 if any(k in f for k in ("_dev", "resid", "cop_low", "supply_high", "vibration_high"))]
    sets = {"F0_original70": f0, "F1_raw": grp("sensor"), "F2_physical": grp("sensor", "physical", "residual", "calendar"),
            "F3_historical": grp("sensor", "lag", "rolling", "change", "trend", "short_long", "sustained"),
            "F4_residual": resid_like, "F5_no_capacity_ratio": [f for f in f0 if not cap(f)],
            "F6_no_load": [f for f in f0 if not cap(f) and not load(f)],
            "F8_enhanced": f0 + enh, "F9_enhanced_no_load": [f for f in f0 + enh if not cap(f) and not load(f)]}
    return sets
