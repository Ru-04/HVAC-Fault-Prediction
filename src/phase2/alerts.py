"""Event-level alert evaluation for a fleet of independent (chiller, validation-segment) units, with the project's alert semantics
(open after k consecutive rows >= threshold, close after `close` hours below, expire after the horizon). Statistics are additive over
units so operating points can be chosen on out-of-fold units and evaluated on held-out folds (nested)."""
import itertools
import numpy as np, pandas as pd
from evaluation import STEPS_PER_DAY, DAYS_PER_MONTH, alert_state, score_notifications, row_metrics

KS = (4, 16, 48, 96)
CLOSE_H = (24, 48)
SMOOTH = {"none": None, "ewma6h": 24, "ewma24h": 96}
STAT = ["faults", "detected", "early", "false", "duplicate", "rows", "alert_rows", "alerts", "scored_rows"]

def smooth(score, span):
    if span is None: return score
    s = pd.Series(score).ffill()
    return s.ewm(span=span, adjust=False).mean().to_numpy(dtype="float32")

def make_unit(fold, chiller, score, fault, onsets, label, scored, horizon):
    return {"fold": fold, "chiller": chiller, "score": {m: smooth(score, sp) for m, sp in SMOOTH.items()}, "fault": fault, "onsets": onsets,
            "label": label, "scored": scored, "H": horizon * STEPS_PER_DAY, "hd": horizon, "n": len(fault), "n_scored": int(np.sum(scored))}

def evaluate_unit(u, thr, k, close_h, sm, want_leads=False):
    s = u["score"][sm]
    above = np.nan_to_num(s, nan=-np.inf) >= thr
    starts, state = alert_state(above, k, close_after=int(close_h * 4), expire_after=u["H"])
    r = score_notifications(starts, u["onsets"], u["fault"], horizon=u["H"])
    half = u["hd"] / 2.0
    early = sum(1 for x in r["leads"] if x is not None and x >= half)
    row = [r["faults"], r["detected"], early, r["false_alerts"], r["duplicate_alerts"], u["n"], int(state.sum()), r["alerts"], u["n_scored"]]
    return (row, r["leads"], starts, state) if want_leads else row

def thresholds(units, n=40, lo=0.5, hi=0.999):
    allv = np.concatenate([u["score"]["none"][u["scored"]] for u in units]); allv = allv[~np.isnan(allv)]
    return np.unique(np.quantile(allv, np.linspace(lo, hi, n)))

def combos(thr_by_sm):
    return [(sm, t, k, c) for sm, ts in thr_by_sm.items() for t in ts for k in KS for c in CLOSE_H]

def compute_stats(units, cl):
    """array [combo, unit, stat]"""
    out = np.zeros((len(cl), len(units), len(STAT)))
    for i, (sm, t, k, c) in enumerate(cl):
        for j, u in enumerate(units):
            out[i, j] = evaluate_unit(u, t, k, c, sm)
    return out

def f1_table(units, cl):
    """pooled row-level F1 per threshold (tie-break only) - computed once per (smoothing, threshold)."""
    cache = {}
    for sm, t, *_ in cl:
        if (sm, t) in cache: continue
        tp = fp = fn = 0
        for u in units:
            m = u["scored"] & ~np.isnan(u["score"][sm]); y = u["label"][m] == 1; p = u["score"][sm][m] >= t
            tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        cache[(sm, t)] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return cache

def months(stats_row):
    """Chiller-months of SCORED time (plan.md section 2): fault, recovery, gap, commissioning and unknown-label rows do not count.
    False alerts raised outside scored rows still count in the numerator, so this is the strict reading."""
    return stats_row[:, STAT.index("scored_rows")].sum() / STEPS_PER_DAY / DAYS_PER_MONTH

def select(stats, cl, f1, unit_mask, budget=0.5):
    """Most early-warned events within `budget` false alerts per chiller-month; ties: higher F1, then higher threshold."""
    best, key = None, (-1, -1.0, -np.inf)
    for i, (sm, t, k, c) in enumerate(cl):
        s = stats[i][unit_mask]
        fa = s[:, STAT.index("false")].sum() / max(months(s), 1e-9)
        if fa > budget: continue
        kk = (s[:, STAT.index("early")].sum(), f1[(sm, t)], t)
        if kk > key: key, best = kk, i
    return best

def summarize(stats_i, unit_mask):
    s = stats_i[unit_mask]; g = lambda n: float(s[:, STAT.index(n)].sum())
    m = months(s)
    return {"events": g("faults"), "detected": g("detected"), "early": g("early"), "missed": g("faults") - g("detected"),
            "early_share": g("early") / g("faults") if g("faults") else np.nan, "detected_share": g("detected") / g("faults") if g("faults") else np.nan,
            "alerts": g("alerts"), "false_alerts": g("false"), "duplicate_alerts": g("duplicate"), "fa_per_chiller_month": g("false") / m if m else np.nan,
            "fa_per_chiller_month_calendar": g("false") / (g("rows") / STEPS_PER_DAY / DAYS_PER_MONTH) if g("rows") else np.nan,
            "chiller_months": m, "share_time_in_alert": g("alert_rows") / g("rows") if g("rows") else np.nan}
