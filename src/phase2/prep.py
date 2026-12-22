"""Cleaning methods P0..P4 for single chillers + cleaning-quality evaluation against the corruption log.

All parameters are fitted on the chiller's own COMMISSIONING window (first 30 days of its own readings; causal self-calibration)
and never use later rows or the corruption log. State resets at each chiller boundary because each chiller is cleaned separately.
  P0  original pipeline logic (src/preprocessing.py), calibrated on the commissioning window
  P1  per-sensor flag/remove run lengths from natural repeat probability + trailing-robust-scale spike detection (P0 imputation)
  P2  P1 + past-only rolling-median imputation (replaces month/hour medians)
  P3  P2 + missingness / gap-duration indicator columns
  P4  P3 + conditional imputation (per-chiller linear model of the sensor on the other sensors, fitted in commissioning)
"""
import numpy as np, pandas as pd
import preprocessing as pp
from preprocessing import SENSORS, SATURATION, LIMITS, FFILL_LIMIT

CAL = 30 * 96

def _prepare(raw):
    data, is_gap = pp.align_to_grid(raw)
    invalid = pp.invalid_mask(data)
    data[SENSORS] = data[SENSORS].mask(invalid)
    return data, is_gap, invalid

def clean_p0(raw):
    data, is_gap, _ = _prepare(raw)
    params = pp.fit_params(data, train_end=data.index[0] + pd.Timedelta(days=30))
    return pp.clean(raw, params)

def _run_params(data, flag_allowed, remove_allowed):
    cal = data.iloc[:CAL]
    flag_run, remove_run = {}, {}
    months = len(cal) / (30 * 96)
    for s in SENSORS:
        v = cal[s]; both = v.notna() & v.shift().notna()
        p = float(np.clip((v == v.shift())[both].mean(), 1e-6, 0.99))
        need = lambda allowed: int(np.ceil(np.log(allowed / (len(cal) / months)) / np.log(p))) + 1
        flag_run[s] = max(3, need(flag_allowed)); remove_run[s] = max(flag_run[s], need(remove_allowed))
    return flag_run, remove_run

def clean_improved(raw, level=1):
    data, is_gap, invalid = _prepare(raw)
    flag_run, remove_run = _run_params(data, 0.5, 0.05)
    # frozen (causal run length)
    frozen = pd.DataFrame(False, index=data.index, columns=SENSORS); frozen_out = frozen.copy()
    for s in SENSORS:
        L = pp.run_length(data[s]); sat = data[s] == SATURATION.get(s, np.nan)
        frozen[s] = (L >= flag_run[s]) & ~sat; frozen_out[s] = (L >= remove_run[s]) & ~sat
    data[SENSORS] = data[SENSORS].mask(frozen_out)
    # spikes against the median of the previous 2 h, scale = trailing 7-day robust sigma (causal)
    res = pp.spike_residual(data)
    sig = (res.abs().rolling(672, min_periods=96).median() * 1.4826).shift(1)
    cal_ratio = (res.abs().iloc[:CAL] / sig.iloc[:CAL].bfill().replace(0, np.nan)).replace([np.inf], np.nan)
    remove_mult = np.maximum(8.0, 1.5 * cal_ratio.quantile(0.999).fillna(8.0))
    sigma = sig.fillna(res.iloc[:CAL].abs().median() * 1.4826)
    spike = res.abs() > 8 * sigma
    spike_out = res.abs() > sigma * remove_mult
    spike_out[pp.FLAG_ONLY] = False
    data[SENSORS] = data[SENSORS].mask(spike_out)
    missing = data[SENSORS].isna() & ~is_gap.to_numpy()[:, None]
    filled = data[SENSORS].ffill(limit=FFILL_LIMIT)
    hour_med = data[SENSORS].iloc[:CAL].groupby(data.index[:CAL].hour).median()
    by_hour = hour_med.reindex(data.index.hour).set_axis(data.index)
    if level >= 2:                                           # past-only rolling median of the last 24 h of valid readings
        roll = data[SENSORS].shift(1).rolling(96, min_periods=8).median()
        filled = filled.fillna(roll)
    if level >= 4:                                           # conditional: linear model of each sensor on the others (commissioning fit)
        X = data[SENSORS].iloc[:CAL]
        for s in SENSORS:
            others = [c for c in SENSORS if c != s]
            ok = X.notna().all(axis=1)
            if ok.sum() > 500:
                A = np.column_stack([np.ones(ok.sum()), X.loc[ok, others]]); coef = np.linalg.lstsq(A, X.loc[ok, s], rcond=None)[0]
                other_vals = data[others].ffill(limit=FFILL_LIMIT).fillna(by_hour[others])
                pred = pd.Series(np.column_stack([np.ones(len(data)), other_vals]) @ coef, index=data.index)
                lo, hi = LIMITS[s]
                filled[s] = filled[s].fillna(pred.clip(lo, hi))
    filled = filled.fillna(by_hour) if level < 2 else filled.fillna(by_hour)
    data[SENSORS] = filled.mask(is_gap.to_numpy()[:, None] & np.ones((1, len(SENSORS)), dtype=bool))
    data["Fault"] = data["Fault"].astype("Int64"); data["is_gap"] = is_gap
    data["n_suspect_spike"] = spike.sum(axis=1); data["n_suspect_frozen"] = frozen.sum(axis=1); data["n_imputed"] = missing.sum(axis=1)
    if level >= 3:
        data["n_missing_6h"] = data["n_imputed"].rolling(24, min_periods=1).sum()
        since = (~(data["n_imputed"] > 0)).astype(int).groupby((data["n_imputed"] > 0).cumsum()).cumsum()
        data["since_last_imputed_h"] = np.minimum(since / 4.0, 72.0)
    flags = []
    for name, mask, removed in [("invalid", invalid, invalid), ("frozen", frozen | frozen_out, frozen_out), ("spike", spike | spike_out, spike_out), ("imputed", missing, missing)]:
        hits = mask.stack(); cells = hits[hits].index
        action = np.where(removed.stack().loc[cells], "filled" if name == "imputed" else "removed", "kept")
        flags.append(pd.DataFrame(cells.tolist(), columns=["Timestamp", "column"]).assign(flag=name, action=action))
    return data, pd.concat(flags, ignore_index=True), {"flag_run": flag_run, "remove_run": remove_run}

METHODS = {"P0": clean_p0, "P1": lambda r: clean_improved(r, 1), "P2": lambda r: clean_improved(r, 2),
           "P3": lambda r: clean_improved(r, 3), "P4": lambda r: clean_improved(r, 4)}

def clean(raw, method="P0"):
    return METHODS[method](raw)

def cleaning_report(raw, log, data, flags, scenarios=None):
    """Counts per injected issue and genuine-reading damage. Uses the corruption log for EVALUATION only."""
    raw_g = raw.drop_duplicates("Timestamp").set_index("Timestamp")[SENSORS]
    cell = log[(log["column"] != "*") & log["issue"].isin(["frozen", "outlier", "invalid", "missing"])].copy()
    cell = cell[cell["Timestamp"].isin(raw_g.index)]
    fl = flags.set_index(["Timestamp", "column"]); fl = fl[~fl.index.duplicated(keep="last")] if len(fl) else fl
    out = {}
    cleaned_vals = data[SENSORS]
    def val(df, t, c): return df.at[t, c]
    for issue, g in cell.groupby("issue"):
        removed = kept_flag = missed = 0
        for t, c in zip(g["Timestamp"], g["column"]):
            if t not in cleaned_vals.index: continue
            r, cl = val(raw_g, t, c), val(cleaned_vals, t, c)
            changed = (pd.isna(r) and not pd.isna(cl)) or (not pd.isna(r) and (pd.isna(cl) or abs(cl - r) > 1e-9))
            flagged = (t, c) in fl.index
            if changed: removed += 1
            elif flagged: kept_flag += 1
            else: missed += 1
        out[issue] = {"injected": len(g), "removed_or_corrected": removed, "flagged_but_kept": kept_flag, "missed": missed}
    # genuine readings removed: cells not in the log whose cleaned value differs from the raw reading (first reading wins)
    logged = set(zip(cell["Timestamp"], cell["column"])) | set(zip(log.loc[log["column"] == "*", "Timestamp"], [None] * 0))
    bad_rows = set(log.loc[log["column"] == "*", "Timestamp"])
    common = raw_g.index.intersection(cleaned_vals.index)
    rv, cv = raw_g.loc[common], cleaned_vals.loc[common]
    diff = (rv.sub(cv).abs() > 1e-9) & rv.notna()
    mask = pd.DataFrame(False, index=common, columns=SENSORS)
    for t, c in zip(cell["Timestamp"], cell["column"]):
        if t in mask.index: mask.at[t, c] = True
    mask.loc[mask.index.isin(bad_rows)] = True        # rows touched by gaps / duplicates are excluded
    genuine_removed = int((diff & ~mask).to_numpy().sum()); genuine_total = int((rv.notna() & ~mask).to_numpy().sum())
    out["genuine_readings"] = {"total": genuine_total, "changed_or_removed": genuine_removed}
    return out
