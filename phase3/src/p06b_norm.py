"""P06b: which adaptive reference works best?  One variant added to the Phase 2 features at a time.
   python phase3/src/p06b_norm.py A | decide
All are causal. Fault and 2-day post-fault rows (observed flag) never enter a reference.
  w7 / w14 / w30   median and MAD over 7 / 14 / 30 days ending 14 days ago
  lag7 / lag42     30-day window ending 7 / 42 days ago (faster / more delayed update)
  ew               exponentially weighted mean and spread (half-life 14 d), delayed 14 d
  freeze           exponentially weighted reference that stops updating while the 24 h deviation exceeds 2 units
  refit            expectation from weather and load re-fitted every 7 days on the 60 days ending 14 days ago"""
import sys
import joblib, numpy as np, pandas as pd
import p3common as C
import p3run, p3features
import p03_detect
import features as F
from dataset import window_count
from phase2 import feats, models

DAY = 96
VARIANTS = ("w7", "w14", "w30", "lag7", "lag42", "ew", "freeze", "refit")
KINDS = ("rf", "xgb", "lr")
TARGET = {"vib_level": ("vibration", 1), "efficiency_loss": ("cop", -1), "power_excess": ("power", 1), "supply_warm": ("supply_temp", 1),
          "indoor_warm": ("indoor_temp", 1), "capacity_drop": ("output_per_load", -1), "load_excess": ("load", 1)}


def floor_of(s):
    ref = s.iloc[:30 * DAY]
    return max(float(1.4826 * (ref - ref.median()).abs().median()), 1e-6)


def window_z(s, ref, days, lag):
    r = ref.rolling(days * DAY, min_periods=max(days * DAY * 2 // 5, DAY))
    med = r.median()
    spread = (ref - med).abs().rolling(days * DAY, min_periods=max(days * DAY * 2 // 5, DAY)).median() * 1.4826
    return (s - med.shift(lag * DAY)) / np.maximum(spread.shift(lag * DAY), floor_of(s) * .5)


def ew_z(s, ref, halflife=14, lag=14):
    m = ref.ewm(halflife=halflife * DAY, min_periods=7 * DAY, ignore_na=True).mean()
    spread = (ref - m).abs().ewm(halflife=halflife * DAY, min_periods=7 * DAY, ignore_na=True).mean() * 1.2533
    return (s - m.shift(lag * DAY)) / np.maximum(spread.shift(lag * DAY), floor_of(s) * .5)


def freeze_z(s, blocked, halflife=14, limit=2.0):
    """Hourly recursion: the reference learns only while the current 24 h deviation is small and no fault is observed."""
    h = s.iloc[::4]; h24 = F.rolling(s, 1).mean().iloc[::4]
    alpha = 1 - .5 ** (1 / (halflife * 24))
    floor = floor_of(s)
    warm = h.iloc[: 30 * 24].dropna()
    mean, spread = float(warm.median()), max(float((warm - warm.median()).abs().median() * 1.4826), floor * .5)
    x, x24, stop = h.to_numpy(float), h24.to_numpy(float), blocked[::4]
    z = np.full(len(h), np.nan)
    for i in range(30 * 24, len(h)):
        unit = max(spread, floor * .5)
        z[i] = (x[i] - mean) / unit
        if x[i] == x[i] and not stop[i] and x24[i] == x24[i] and abs(x24[i] - mean) / unit < limit:
            mean += alpha * (x[i] - mean)
            spread += alpha * (abs(x[i] - mean) * 1.2533 - spread)
    return pd.Series(z, index=h.index).reindex(s.index, method="ffill", limit=3)


def refit_residual(signals, name, blocked):
    """signal minus a regression on weather/load fitted on the 60 days ending 14 days earlier; refitted every 7 days."""
    target, sign = TARGET[name]
    x = F.design(signals, name != "load_excess"); y = signals[target].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1) & ~blocked
    n = len(y); out = np.full(n, np.nan)
    first = ok.copy(); first[30 * DAY:] = False
    coef = np.linalg.lstsq(x[first], y[first], rcond=None)[0]
    for start in range(0, n, 7 * DAY):
        hi = start - 14 * DAY; lo = max(hi - 60 * DAY, 0)
        if hi > 0:
            m = np.flatnonzero(ok[lo:hi]) + lo
            if len(m) >= 20 * DAY:
                coef = np.linalg.lstsq(x[m], y[m], rcond=None)[0]
        stop = min(start + 7 * DAY, n)
        out[start:stop] = sign * (y[start:stop] - x[start:stop] @ coef)
    return pd.Series(out, index=signals.index)


def variant_features(data, name):
    sig = p03_detect.signals(data)
    fault = data["Fault"].fillna(0).astype(int).to_numpy()
    blocked = (window_count(fault, behind=2 * DAY) > 0) | (fault == 1)
    physical = F.physical_signals(data) if name == "refit" else None
    out = {}
    for s_name in p3features.SIGNALS:
        s = sig[s_name]; ref = s.where(~blocked)
        if name in ("w7", "w14", "w30"):
            z = window_z(s, ref, int(name[1:]), 14)
        elif name in ("lag7", "lag42"):
            z = window_z(s, ref, 30, int(name[3:]))
        elif name == "ew":
            z = ew_z(s, ref)
        elif name == "freeze":
            z = freeze_z(s, blocked)
        elif s_name == "vib_variability":
            z = window_z(s, ref, 30, 14)
        else:
            r = refit_residual(physical, s_name, blocked)
            z = r / max(floor_of(s), 1e-6)
        for label, days in (("24h", 1), ("72h", 3), ("7d", 7)):
            out[f"n_{s_name}_{label}"] = F.rolling(z, days).mean()
    X = pd.DataFrame(out, index=data.index).astype("float32")
    X[data["is_gap"]] = np.nan
    return X


def extras(variant, name):
    path = C.out_dir("cache") / f"norm_{name}_{variant}.joblib"
    if path.exists():
        return joblib.load(path)
    chillers = C.fleet.load_set("development", variant, "P0")
    out = {c: variant_features(ch["data"], name) for c, ch in sorted(chillers.items())}
    joblib.dump(out, path, compress=3)
    return out


def job(variant, kind, extra):
    def fn(fold, k):
        aug = p3features.augment(fold, extra)
        g = p3run.feature_groups(aug)
        cols = g["base"] + [c for c in aug["train"].columns if c.startswith("n_")]
        model, _ = models.fit_model(kind, C.SELECTION[variant]["best"][kind], aug, cols, h=14, seed=42, n_jobs=2)
        return model.predict_items(aug["val"])
    return fn


def main(variant):
    out = C.out_dir("p06b")
    for name in VARIANTS:
        extra = extras(variant, name)
        jobs = {f"{name}__{k}": job(variant, k, extra) for k in KINDS}
        todo = {n: f for n, f in jobs.items() if not all((p3run.oof_path(variant, n) / f"fold{k}.joblib").exists() for k in C.FOLDS)}
        for k in C.FOLDS if todo else ():
            fold = C.fleet.get_fold("development", variant, "P0", k)
            for n, f in todo.items():
                p = p3run.oof_path(variant, n) / f"fold{k}.joblib"
                if not p.exists():
                    joblib.dump(f(fold, k), p, compress=3)
        print(variant, name, "fitted", flush=True)
    rows = []
    for k in KINDS:
        rows += p3run.evaluate(variant, f"control__{k}", C.scores(variant, k))
        for name in VARIANTS:
            rows += p3run.evaluate(variant, f"{name}__{k}", p3run.load(variant, f"{name}__{k}"))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
    print("scored", flush=True)


def decide():
    out = C.out_dir("p06b")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB"])
    rows = []
    for name in VARIANTS:
        for k in KINDS:
            detail, kept = p3run.compare(t, f"control__{k}", f"{name}__{k}")
            rows += [{"experiment": "P06b", "change": name, "model": k, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    decide() if sys.argv[1] == "decide" else main(sys.argv[1])
