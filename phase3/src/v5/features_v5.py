"""V5 candidate feature group (v_): how the signals of one chiller line up in time. Causal: every value at time t uses readings at or before t.

The V5 generator moves different channels at different speeds (a leading channel, lagging ones). The d_ features describe each channel on its own
and then count how many are high. These add the shape of that picture:
  v_lead_gap          highest signal minus the median signal (one channel moving ahead of the others)
  v_n_above1_72h      signals whose 3-day mean is above 1 spread units (lower bar than d_signals_above2, so earlier)
  v_top2_7d           mean of the two highest 7-day signal means
  v_largest_rise3d    slope of the highest signal over 3 days
  v_largest_floor7d   lowest value of the highest signal over 7 days (persistent, not a passing disturbance)
  v_largest_ew_trend  1-day against 7-day exponential average of the highest signal
Signals are the recent_z deviations of p3features (own recent healthy behaviour as reference), CORE channels only.
"""
import joblib
import numpy as np
import pandas as pd

import features as F
import p3common as C
import p3features as P
import p3long

DAY = 96


def v5_features(data, z=None):
    z = P.recent_z(data) if z is None else z
    day1 = np.vstack([F.rolling(z[name], 1).mean().to_numpy() for name in P.CORE])
    day3 = np.vstack([F.rolling(z[name], 3).mean().to_numpy() for name in P.CORE])
    day7 = np.vstack([F.rolling(z[name], 7).mean().to_numpy() for name in P.CORE])
    index = data.index

    def finite(a):
        return np.where(np.isfinite(a), a, -np.inf)

    top = np.sort(finite(day1), axis=0)[::-1]
    none = ~np.isfinite(day1).any(axis=0)
    largest = pd.Series(np.where(none, np.nan, top[0]), index=index)
    median = pd.Series(pd.DataFrame(day1.T).median(axis=1).to_numpy(), index=index)
    top7 = np.sort(finite(day7), axis=0)[::-1]
    none7 = ~np.isfinite(day7).any(axis=0)
    ew = lambda days: largest.ewm(halflife=days * DAY, adjust=False, min_periods=DAY).mean()
    out = pd.DataFrame({
        "v_lead_gap": largest - median,
        "v_n_above1_72h": pd.Series(np.where(~np.isfinite(day3).any(axis=0), np.nan, (finite(day3) > 1).sum(axis=0)), index=index),
        "v_top2_7d": pd.Series(np.where(none7, np.nan, np.where(np.isfinite(top7[:2]), top7[:2], 0).mean(axis=0)), index=index),
        "v_largest_rise3d": F.rolling_slope(largest, 3),
        "v_largest_floor7d": largest.rolling(7 * DAY, min_periods=3 * DAY).min(),
        "v_largest_ew_trend": ew(1) - ew(7),
    })
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def extras_v5(set_name, variant, chillers):
    """cid -> all earlier extras (r_, d_, h_, l_) joined with the v_ columns; cached per set."""
    path = C.out_dir("cache") / f"extrav5_{set_name}_{variant}.joblib"
    if path.exists():
        return joblib.load(path)
    base = p3long.extras_all(set_name, variant, chillers)
    out = {}
    for cid, chiller in sorted(chillers.items()):
        extra = v5_features(chiller["data"])
        extra[chiller["data"]["is_gap"]] = np.nan
        out[cid] = pd.concat([base[cid], extra], axis=1)
    joblib.dump(out, path, compress=3)
    return out


def folds_with_extras(variant):
    """Development folds with the extra columns, replacing p3run.folds_with_extras for V5 runs."""
    chillers = C.fleet.load_set("development", variant, "P0")
    extra = extras_v5("development", variant, chillers)
    for k in C.FOLDS:
        yield k, P.augment(C.fleet.get_fold("development", variant, "P0", k), extra)
