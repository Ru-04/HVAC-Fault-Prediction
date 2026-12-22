"""Long-window pre-fault features (l_), added in the final Random Forest round.  Every value at time t uses rows at or before t.

Why these (see phase3/docs/fault_pattern_analysis.md): the pattern analysis found precursors only inside the last ~14 days, strongest in the last 7,
with the earliest and clearest signal in vibration level / variability (mechanical faults, AUC .63 at 21-15 days, .72 at 14-8) and in indoor / supply
temperature (cooling faults, .66 / .57 at 21-15 days). The existing r_ features stop at 7 days, so 14- and 30-day behaviour, instability, trend and the
difference between recent and long-run behaviour were not visible to the model.

Each of 8 signals is measured against this chiller's OWN recent healthy behaviour (same reference as r_: median and spread of the 24 days that ended
21 days ago, past fault and recovery rows left out), so a load or season change on its own does not appear as a degradation. The 8th signal is the
supply-return temperature difference (load- and weather-adjusted, smaller than expected = worse); the raw difference is NOT used because it falls
as load rises (AUC .40-.45 before faults, i.e. it moves with load, not with faults).
  l_<s>_m14 / _m30      mean over 14 / 30 days                     (level)
  l_<s>_short_long      mean of last 3 days minus mean of last 30  (is it getting worse now?)
  l_<s>_sd14            standard deviation over 14 days            (instability)
  l_<s>_max14           largest hourly value in 14 days            (upper tail)
  l_<s>_slope14         least-squares slope over 14 days           (gradual drift)
  l_<s>_chg7            mean of last 7 days minus mean of the 7 before (rate of change)
  l_pct_*               percentage change of the raw vibration / COP / cooling dT, last 7 days against the 21 days before them
  l_n_above1, l_top3    how many signals, and how much in total, stand above their 14-day normal (multi-sensor agreement)
Computed on hourly values, so it is cheap."""
import numpy as np, pandas as pd
import joblib
import p3common as C
import p3features as P
import features as F
from dataset import window_count

DAY = 96
NAMES = ("vib_level", "vib_variability", "efficiency_loss", "power_excess", "supply_warm", "indoor_warm", "capacity_drop", "dt_resid")


def _z(s, after_fault, comm_floor_series):
    ref = s.where(~after_fault)
    roll = ref.rolling(24 * DAY, min_periods=10 * DAY)
    med = roll.median().shift(21 * DAY)
    spread = (ref - roll.median()).abs().rolling(24 * DAY, min_periods=10 * DAY).median().shift(21 * DAY) * 1.4826
    floor = max(float(1.4826 * (comm_floor_series - comm_floor_series.median()).abs().median()), 1e-6)
    return (s - med) / np.maximum(spread, floor * .5)


def dt_resid(data):
    """Supply-return difference minus what load and weather explain, fitted on the first 30 healthy days; sign: smaller than expected = positive."""
    s = F.physical_signals(data)
    comm = np.zeros(len(data), bool); comm[: 30 * DAY] = True
    comm &= (data["Fault"].fillna(0).to_numpy() == 0) & ~data["is_gap"].to_numpy() & (data["n_imputed"].to_numpy() == 0)
    x = F.design(s, True); y = s["cooling_dt"].to_numpy(float)
    ok = comm & np.isfinite(y) & np.isfinite(x).all(axis=1)
    return -pd.Series(y - x @ np.linalg.lstsq(x[ok], y[ok], rcond=None)[0], index=s.index)


def _slope(h, window):
    t = pd.Series(np.arange(len(h)) / 24.0, index=h.index).where(h.notna())
    tot = lambda v: v.rolling(window, min_periods=1).sum()
    n = tot(h.notna().astype(float)); sx, sy, sxx, sxy = tot(t), tot(h), tot(t * t), tot(t * h)
    return ((n * sxy - sx * sy) / (n * sxx - sx ** 2)).where(n >= window // 2)


def long_features(data):
    sig = P.p03_detect.signals(data)
    sig["dt_resid"] = dt_resid(data)
    fault = data["Fault"].fillna(0).astype(int).to_numpy()
    after_fault = pd.Series((window_count(fault, behind=2 * DAY) > 0) | (fault == 1), index=data.index)
    comm = slice(0, 30 * DAY)
    out = {}
    means14 = {}
    for name in NAMES:
        z = _z(sig[name], after_fault, sig[name].iloc[comm])
        h = z.rolling(4, min_periods=2).mean().iloc[::4]                    # hourly
        w = lambda days, fn: getattr(h.rolling(days * 24, min_periods=days * 12), fn)()
        m3, m7, m14, m30 = w(3, "mean"), w(7, "mean"), w(14, "mean"), w(30, "mean")
        out[f"l_{name}_m14"] = m14
        out[f"l_{name}_m30"] = m30
        out[f"l_{name}_short_long"] = m3 - m30
        out[f"l_{name}_sd14"] = w(14, "std")
        out[f"l_{name}_max14"] = w(14, "max")
        out[f"l_{name}_slope14"] = _slope(h, 14 * 24)
        out[f"l_{name}_chg7"] = m7 - m7.shift(7 * 24)
        means14[name] = m14
    M = pd.DataFrame(means14)
    top = np.sort(np.nan_to_num(M.to_numpy(), nan=-np.inf), axis=1)[:, ::-1]
    none = ~np.isfinite(M.to_numpy()).any(axis=1)
    out["l_n_above1"] = pd.Series(np.where(none, np.nan, (np.nan_to_num(M.to_numpy(), nan=-np.inf) > 1).sum(axis=1)), index=M.index)
    out["l_top3"] = pd.Series(np.where(none, np.nan, np.where(np.isfinite(top[:, :3]), top[:, :3], 0).sum(axis=1)), index=M.index)
    s = F.physical_signals(data)
    for col, label in (("vibration", "vib"), ("cop", "cop"), ("cooling_dt", "dt")):
        hh = s[col].rolling(4, min_periods=2).mean().iloc[::4]
        last = hh.rolling(7 * 24, min_periods=3 * 24).mean()
        before = hh.rolling(21 * 24, min_periods=7 * 24).mean().shift(7 * 24)
        out[f"l_pct_{label}_7d"] = ((last - before) / before.abs().clip(lower=1e-6)).clip(-3, 3)
    X = pd.DataFrame(out).reindex(data.index, method="ffill").replace([np.inf, -np.inf], np.nan).astype("float32")
    X[data["is_gap"]] = np.nan
    return X


def extras_all(set_name, variant, chillers):
    """cid -> the earlier extras (r_, d_, h_) joined with the l_ features; cached, never built for sealed sets (the loaders refuse them)."""
    path = C.out_dir("cache") / f"extralong_{set_name}_{variant}.joblib"
    if path.exists():
        return joblib.load(path)
    base = P.extras(set_name, variant, chillers)
    out = {cid: pd.concat([base[cid], long_features(ch["data"])], axis=1) for cid, ch in sorted(chillers.items())}
    joblib.dump(out, path, compress=3)
    return out
