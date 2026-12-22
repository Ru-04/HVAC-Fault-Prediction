"""Evaluation functions that do not know where the data lives: they use whatever paths p3common / fleetio currently point at.
evaluate.py (V5 paths) and parity_check.py (original paths) both call them, so Original, V4 and V5 numbers come from the same code.
"""
import numpy as np
import pandas as pd

import metrics_core as M
import p16_alerts as P16
import p3common as C
import p3run
from phase2 import alerts

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("v4_evalkit", Path(__file__).resolve().parents[1] / "v4" / "evalkit.py")
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

EXPIRIES = (7, 14)
BUDGET = .5
SYSTEMS = ("control__rf", "plus_degradation__rf", "plus_v5__rf")


def rng():
    return np.random.default_rng(2026)


def operating_point(us, expiry_days=7):
    """Alert setting with the most faults warned 7+ days early within 0.5 false alerts per chiller-month on units `us` (same search as final_rf.operating_point)."""
    cl = P16.grid(us)
    key = [(c[0], c[1], c[3], c[4]) for c in cl]
    f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
    stats = P16.stats_custom(us, cl, K.above_fn, cooldown=0, expire=expiry_days * 96)
    j = alerts.select(stats, key, f1, np.ones(len(us), bool), BUDGET)
    if j is None:
        return None
    smoothing, threshold, k, close = key[j]
    return {"smoothing": smoothing, "threshold": float(threshold), "consecutive_rows": int(k), "close_hours": float(close), "expiry_days": expiry_days}


def unit_of(c):
    return alerts.make_unit(0, c["chiller"], c["score"], c["fault"], c["onsets"], c["label"], c["scored"], 14)


def dev_scores(variant, system):
    return C.scores(variant, "rf") if system == "control__rf" else p3run.load(variant, system)


def dev_nested(variant, events_dir, system_labels):
    """Out-of-fold results with the alert setting of each fold chosen on the other three folds. Returns window rows, alert rows, event rows.
    events_dir: folder of the development chillers (<events_dir>/<chiller>/metadata/fault_events.csv)."""
    meta = C.meta(variant)
    folds = np.array([m["fold"] for m in meta])
    r = rng()
    win, alr, evs = [], [], []
    for system, system_label in system_labels.items():
        us = C.units(variant, dev_scores(variant, system))
        valid = [u["scored"] & ~np.isnan(u["score"]["none"]) for u in us]
        y = [u["label"][m].astype(int) for u, m in zip(us, valid)]
        s = [u["score"]["none"][m] for u, m in zip(us, valid)]
        f1_thr = {int(k): M.f1_threshold(np.concatenate([y[i] for i in np.flatnonzero(folds != k)]), np.concatenate([s[i] for i in np.flatnonzero(folds != k)])) for k in sorted(set(folds))}
        cl = P16.grid(us)
        key = [(c[0], c[1], c[3], c[4]) for c in cl]
        f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
        for expiry in EXPIRIES:
            stats = P16.stats_custom(us, cl, K.above_fn, cooldown=0, expire=expiry * 96)
            total, chosen = C.nested(cl, stats, folds, lambda st, mask: alerts.select(st, key, f1, mask, BUDGET))
            label = {"system": system_label, "split": "development out-of-fold", "alert_expiry_days": expiry}
            at_alert, at_f1 = [], []
            for i, (u, m) in enumerate(zip(us, valid)):
                k, c = int(folds[i]), chosen[int(folds[i])]
                pred = np.zeros(m.sum(), bool) if c is None else (np.nan_to_num(u["score"][c[0]], nan=-np.inf) >= c[1])[m]
                base = {"chiller": u["chiller"], "group": "regular schedule", "fold": k, "y": y[i], "s": s[i]}
                at_alert.append({**base, "pred": pred, "thr": np.nan if c is None else float(c[1])})
                at_f1.append({**base, "pred": s[i] >= f1_thr[k], "thr": f1_thr[k]})
                if c is not None:
                    table = pd.read_csv(Path(events_dir) / meta[i]["cid"] / "metadata" / "fault_events.csv", parse_dates=["onset"])
                    evs += [{**e, **label, "set": "development", "group": "regular schedule"} for e in K.unit_events(u, tuple(c), K.event_types(table, len(u["onsets"])), expiry)]
            win += M.window_rows(label, at_alert, "alert threshold (nested)", r) + (M.window_rows(label, at_f1, "F1-maximising threshold (nested)", r) if expiry == 7 else [])
            alr += M.alert_rows(label, total, ["regular schedule"] * len(us), r)
    return win, alr, evs


def fleet_rows(scored, ops, system_labels, split_name, op_source, events_dir_of, expiries=EXPIRIES):
    """scored: system -> list of chiller containers; ops: system -> {expiry: operating point}; events_dir_of(set name)/<chiller>/metadata/fault_events.csv.
    Returns window rows, alert rows, event rows, per-chiller alert counts."""
    r = rng()
    win, alr, evs, per_chiller = [], [], [], []
    for system, items in scored.items():
        us = [unit_of(c) for c in items]
        for expiry in expiries:
            op = ops[system][expiry]
            opt = (op["smoothing"], op["threshold"], op["threshold"], op["consecutive_rows"], op["close_hours"])
            label = {"system": system_labels[system], "split": split_name, "alert_expiry_days": expiry, "threshold_source": op_source}
            at_alert, stat = [], []
            for c, u in zip(items, us):
                m = c["scored"] & ~np.isnan(c["score"])
                at_alert.append({"chiller": c["chiller"], "group": c["group"], "y": c["label"][m].astype(int), "s": c["score"][m],
                                 "pred": (np.nan_to_num(u["score"][op["smoothing"]], nan=-np.inf) >= op["threshold"])[m], "thr": op["threshold"]})
                row = P16.stats_custom([u], [opt], K.above_fn, expire=expiry * 96)[0, 0]
                stat.append(row)
                table = pd.read_csv(Path(events_dir_of(c["set"])) / c["chiller"] / "metadata" / "fault_events.csv", parse_dates=["onset"])
                evs += [{**e, **label, "set": c["set"], "group": c["group"]} for e in K.unit_events(u, opt, K.event_types(table, len(u["onsets"])), expiry)]
                per_chiller.append({**label, "set": c["set"], "chiller": c["chiller"], **dict(zip(alerts.STAT, row))})
            win += M.window_rows(label, at_alert, "alert threshold (" + op_source + ")", r)
            alr += M.alert_rows(label, np.array(stat), [c["group"] for c in items], r)
    return win, alr, evs, per_chiller
