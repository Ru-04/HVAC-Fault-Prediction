"""Leakage detector battery + deliberate-defect (mutation) harness. Phase 2, additive.

A *pipeline* is a dict of callables on a cleaned single-chiller frame `data` (index = timestamp):
    build(data)               -> feature DataFrame (same index)
    fit(data, train_mask)     -> parameters (anything comparable) fitted from `train_mask` rows only
Detectors return (passed: bool, message). A mutation is a deliberately defective pipeline; the suite reports which detectors fire.
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

SENSOR_COLS = ["Outdoor_Temp_C", "Indoor_Temp_C", "Humidity_%", "Chiller_Load_%", "Supply_Air_Temp_C", "Return_Air_Temp_C",
               "Power_kW", "COP", "Vibration_mm_s"]


def d_causality(build, data, cut_points, seed=0):
    """D1: features at rows <= t must not change when ALL later sensor readings and Fault values are replaced."""
    base = build(data)
    rng = np.random.default_rng(seed)
    for t in cut_points:
        d2 = data.copy()
        n_future = len(d2) - t - 1
        for c in SENSOR_COLS:
            d2.iloc[t + 1:, d2.columns.get_loc(c)] = d2[c].iloc[t + 1:].to_numpy() * rng.uniform(0.5, 1.5, n_future) + rng.normal(0, 1, n_future)
        d2.iloc[t + 1:, d2.columns.get_loc("Fault")] = rng.integers(0, 2, n_future)
        f2 = build(d2)
        a, b = base.iloc[: t + 1].to_numpy(dtype=float), f2.iloc[: t + 1].to_numpy(dtype=float)
        if not np.allclose(a, b, equal_nan=True, rtol=1e-4, atol=1e-5):
            bad = base.columns[~np.all(np.isclose(a, b, equal_nan=True, rtol=1e-4, atol=1e-5), axis=0)]
            return False, f"features depend on rows after t={t}: {list(bad)[:3]}"
    return True, "no feature at t changes when later rows change"


def d_label_proxy(features, label, scored, limit=0.95):
    """D3: no single feature may nearly separate the future-fault label (a label copy or a near copy)."""
    m = scored & ~np.isnan(label)
    worst = ("", 0.0)
    for c in features.columns:
        x = features[c].to_numpy(dtype=float)[m]
        if np.nanstd(x) == 0 or len(np.unique(label[m])) < 2: continue
        a = roc_auc_score(label[m], np.nan_to_num(x, nan=np.nanmedian(x)))
        a = max(a, 1 - a)
        if a > worst[1]: worst = (c, a)
    return worst[1] <= limit, f"max single-feature AUC {worst[1]:.3f} ({worst[0]})"


def d_metadata(features, forbidden, limit=0.9):
    """D4: no feature may duplicate simulator metadata (hidden degradation, lifecycle phase, fault type, capacity)."""
    for name, series in forbidden.items():
        s = np.asarray(series, dtype=float)
        for c in features.columns:
            x = features[c].to_numpy(dtype=float)
            ok = ~np.isnan(x) & ~np.isnan(s)
            if ok.sum() > 100 and np.std(x[ok]) > 0 and np.std(s[ok]) > 0 and abs(np.corrcoef(x[ok], s[ok])[0, 1]) > limit:
                return False, f"feature {c} correlates {np.corrcoef(x[ok], s[ok])[0, 1]:.2f} with simulator metadata '{name}'"
    return True, "no feature mirrors simulator metadata"


def d_fit_boundary(fit, data, train_mask, later_rows):
    """D5: fitted parameters must be identical when every row outside the training partition is replaced."""
    p1 = fit(data, train_mask)
    d2 = data.copy()
    rng = np.random.default_rng(1)
    for c in SENSOR_COLS:
        d2.iloc[later_rows, d2.columns.get_loc(c)] = d2[c].iloc[later_rows].to_numpy() * rng.uniform(0.5, 1.5, len(later_rows)) + 5
    p2 = fit(d2, train_mask)
    same = all(np.allclose(np.asarray(p1[k], dtype=float), np.asarray(p2[k], dtype=float), equal_nan=True) for k in p1)
    return same, "parameters unchanged by non-training rows" if same else "parameters use rows outside the training partition"


def d_selection_invariance(select, X, y, train_idx, test_idx, seed=0):
    """D10: a feature/hyper-parameter selection must not change when held-out labels are permuted."""
    a = select(X, y, train_idx)
    y2 = y.copy()
    y2[test_idx] = np.random.default_rng(seed).permutation(y2[test_idx])
    b = select(X, y2, train_idx)
    return list(a) == list(b), "selection independent of held-out labels" if list(a) == list(b) else "selection changed with held-out labels"


def d_purge(train_idx, valid_idx, label_horizon):
    """D6: no training row's label window (t, t+H] may reach into the validation rows of the same series."""
    if len(train_idx) == 0 or len(valid_idx) == 0: return True, "empty"
    gap = valid_idx.min() - train_idx[train_idx < valid_idx.min()].max() if (train_idx < valid_idx.min()).any() else 10**9
    return gap > label_horizon, f"closest training row is {gap} steps before validation (needs > {label_horizon})"


def d_lifecycles(lifecycles, partition):
    """D7: each fault lifecycle (degradation start .. recovery end) lies wholly in one partition. lifecycles: [(a,b)] row ranges."""
    for a, b in lifecycles:
        if len(set(partition[a:b + 1]) - {""}) > 1:
            return False, f"lifecycle rows {a}-{b} cross partitions {set(partition[a:b + 1])}"
    return True, "no lifecycle crosses a partition boundary"


def d_chiller_isolation(build_pair):
    """D9: features of chiller X must be identical when chiller Y's data changes. build_pair(perturb_other)-> (X_features)."""
    a, b = build_pair(False), build_pair(True)
    ok = np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
    return ok, "features of one chiller independent of other chillers" if ok else "features of one chiller change with another chiller's data"


def d_final_access(source_text_by_file, allowed=()):
    """D8: development code must not reference the sealed final-test location."""
    hits = [f for f, t in source_text_by_file.items() if "final_test" in t and f not in allowed]
    return not hits, "no development file references final_test" if not hits else f"references final_test: {hits}"
