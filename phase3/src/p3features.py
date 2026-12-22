"""New causal features. Every value at time t uses readings, and the observed Fault flag, at t or earlier only.
  r_  (P06)   each signal against this chiller's OWN RECENT behaviour: median and spread of the 24 days ending 21 days ago,
              with past fault and recovery rows left out of that reference
  d_  (P07)   accumulation, persistence, trend and agreement of those deviations
  h_  (P07-H) repair history read from the observed Fault flag
All are independent of the fold, so they are computed once per chiller."""
import numpy as np, pandas as pd
import joblib
import p3common as C
import p03_detect
import features as F
from dataset import window_count

DAY = 96
SIGNALS = ("vib_level", "vib_variability", "efficiency_loss", "power_excess", "supply_warm", "indoor_warm", "capacity_drop", "load_excess")
CORE = ("vib_level", "vib_variability", "efficiency_loss", "supply_warm", "indoor_warm", "capacity_drop")


def recent_z(data):
    """(per signal) deviation of the signal from its recent healthy median, in units of its recent spread."""
    sig = p03_detect.signals(data)
    fault = data["Fault"].fillna(0).astype(int).to_numpy()
    after_fault = (window_count(fault, behind=2 * DAY) > 0) | (fault == 1)
    z = {}
    for name in SIGNALS:
        s = sig[name]
        ref = s.where(~after_fault)
        roll = ref.rolling(24 * DAY, min_periods=10 * DAY)
        med = roll.median().shift(21 * DAY)
        spread = (ref - ref.rolling(24 * DAY, min_periods=10 * DAY).median()).abs().rolling(24 * DAY, min_periods=10 * DAY).median().shift(21 * DAY) * 1.4826
        floor = max(float(1.4826 * (s.iloc[:30 * DAY] - s.iloc[:30 * DAY].median()).abs().median()), 1e-6)
        z[name] = (s - med) / np.maximum(spread, floor * .5)
    return pd.DataFrame(z, index=data.index)


def recent_features(data, z=None):
    z = recent_z(data) if z is None else z
    out = {}
    for name in SIGNALS:
        for label, days in (("24h", 1), ("72h", 3), ("7d", 7)):
            out[f"r_{name}_{label}"] = F.rolling(z[name], days).mean()
    return pd.DataFrame(out, index=data.index)


def cusum(x, k=.5, cap=500.0):
    """S(t) = min(cap, max(0, S(t-1) + x(t) - k)); missing readings leave S unchanged."""
    out = np.zeros(len(x)); s = 0.0
    for i, v in enumerate(x):
        if v == v:
            s = min(cap, max(0.0, s + v - k))
        out[i] = s
    return out


def degradation_features(data, z=None):
    z = recent_z(data) if z is None else z
    out = {}
    for name in CORE:
        m = F.rolling(z[name], 1).mean()
        hourly = m.iloc[::4]
        out[f"d_{name}_cusum"] = pd.Series(cusum(hourly.to_numpy() / 24.0, k=.5 / 24.0, cap=60.0), index=hourly.index).reindex(data.index, method="ffill")
        high = (m > 2).where(m.notna()).astype(float)
        run = high.fillna(0).astype(int); grp = (run == 0).cumsum()
        out[f"d_{name}_hours_above2"] = np.minimum(run.groupby(grp).cumsum() / 4.0, 168.0)
        out[f"d_{name}_share7d"] = F.rolling((m > 1.5).where(m.notna()).astype(float), 7).mean()
        out[f"d_{name}_floor7d"] = m.rolling(7 * DAY, min_periods=3 * DAY).min()          # raised floor = persistent, not a passing disturbance
        ew = lambda days: m.ewm(halflife=days * DAY, adjust=False, min_periods=DAY).mean()
        out[f"d_{name}_ew_trend"] = ew(1) - ew(7)
        slope = F.rolling_slope(m, 3)
        out[f"d_{name}_acceleration"] = slope - slope.shift(3 * DAY)
    level = np.vstack([F.rolling(z[name], 1).mean().to_numpy() for name in CORE])
    filled = np.nan_to_num(level, nan=-np.inf)
    top = np.sort(filled, axis=0)[::-1]
    none = ~np.isfinite(level).any(axis=0)
    out["d_signals_above2"] = pd.Series(np.where(none, np.nan, (filled > 2).sum(axis=0)), index=data.index)
    out["d_largest"] = pd.Series(np.where(none, np.nan, top[0]), index=data.index)
    out["d_top3_sum"] = pd.Series(np.where(none, np.nan, np.where(np.isfinite(top[:3]), top[:3], 0).sum(axis=0)), index=data.index)
    return pd.DataFrame(out, index=data.index)


def history_features(data):
    """Repair history known at time t: the Fault flag up to t."""
    fault = data["Fault"].fillna(0).astype(int).to_numpy()
    n = len(fault)
    starts = np.flatnonzero((fault == 1) & (np.r_[0, fault[:-1]] == 0))
    ends = np.flatnonzero((fault == 0) & (np.r_[0, fault[:-1]] == 1))     # first healthy row after a fault
    since = np.arange(n) / DAY
    count = np.zeros(n)
    for e in ends:
        since[e:] = (np.arange(n - e)) / DAY
        count[e:] += 1
    interval = np.full(n, np.nan)
    for i in range(1, len(starts)):
        interval[starts[i]:] = np.mean(np.diff(starts[:i + 1])) / DAY
    last_len = np.full(n, np.nan)
    for s in starts:
        e = ends[ends > s]
        if len(e):
            last_len[e[0]:] = (e[0] - s) / DAY
    return pd.DataFrame({"h_days_since_repair": since, "h_faults_so_far": count, "h_mean_interval_days": interval,
                         "h_since_over_interval": since / interval, "h_last_fault_days": last_len}, index=data.index)


def extras(set_name, variant, chillers):
    """cid -> DataFrame of all new features (cached; never built for sealed sets because the loaders refuse them)."""
    path = C.out_dir("cache") / f"extra_{set_name}_{variant}.joblib"
    if path.exists():
        return joblib.load(path)
    out = {}
    for cid, ch in sorted(chillers.items()):
        d = ch["data"]; z = recent_z(d)
        X = pd.concat([recent_features(d, z), degradation_features(d, z), history_features(d)], axis=1).astype("float32")
        X[d["is_gap"]] = np.nan
        out[cid] = X
    joblib.dump(out, path, compress=3)
    return out


def augment(fold, extra):
    """A copy of a Phase 2 fold with the new columns joined to its training rows, hourly history and evaluation items."""
    tr = fold["train"]
    parts = []
    for cid, g in tr.groupby("_chiller", sort=False):
        add = extra[cid].iloc[g["_pos"].to_numpy()]
        assert (add.index == g.index).all()
        parts.append(pd.concat([g, add], axis=1))
    out = {**fold, "train": pd.concat(parts)}
    out["train_hourly"] = {cid: (pd.concat([X, extra[cid].loc[X.index]], axis=1), ok) for cid, (X, ok) in fold["train_hourly"].items()}
    out["val"] = [{**it, "X": pd.concat([it["X"], extra[it["cid"]].loc[it["X"].index]], axis=1)} for it in fold["val"]]
    return out
