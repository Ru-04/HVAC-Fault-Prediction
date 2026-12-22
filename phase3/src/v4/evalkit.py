"""Per-event alert evaluation shared by the original-data and v4-data runs (same definitions as the benchmark: an alert is true if a fault onset follows
within 14 days; early = lead >= 7 days; false alerts per scored chiller-month; nested operating point at 0.5 false alerts/chiller-month).
Adds what the benchmark tables do not have: fault type per event, lead in days, and a 'first alert in the 30 days before the fault' lead."""
import numpy as np, pandas as pd
import p3common as C
import p16_alerts as P16
from phase2 import alerts

DAY = 96


def above_fn(u, sm, hi, lo): return np.nan_to_num(u["score"][sm], nan=-np.inf) >= hi


def event_types(chiller_dir_events, n_on):
    ev = chiller_dir_events.sort_values("onset")
    assert len(ev) >= n_on
    return list(ev.type.iloc[len(ev) - n_on:]) if n_on else []


def unit_events(u, op, types, expiry_days):
    """rows: one per scored fault event of the unit under alert setting op=(sm,hi,lo,k,close)."""
    sm, hi, lo, k, close = op
    starts, state = P16.with_cooldown(above_fn(u, sm, hi, lo), k, int(close * 4), expiry_days * DAY, 0)
    r = alerts.score_notifications(starts, u["onsets"], u["fault"], horizon=u["H"])
    st = np.asarray(starts, int); rows = []
    for o, lead, typ in zip(u["onsets"], r["leads"], types):
        d = None if lead is None else float(lead)   # score_notifications reports leads in days
        first30 = [(o - s) / DAY for s in st if 0 < o - s <= 30 * DAY]
        rows.append({"chiller": u["chiller"], "type": typ, "detected": lead is not None, "lead_days": d,
                     "early7": d is not None and d >= 7, "lead_ge10": d is not None and d >= 10,
                     "alert_30d_before_ge14": bool(first30 and max(first30) >= 14)})
    return rows


def dev_oof(variant, name, events_of, budget=.5, expiry_days=7):
    """Nested (4 chiller-group folds) alert evaluation of saved out-of-fold scores. events_of(chiller_id) -> fault_events DataFrame.
    Returns (summary dict, per-event DataFrame, per-chiller DataFrame)."""
    sc = C.scores(variant, "rf") if name == "control__rf" else __import__("p3run").load(variant, name)
    us = C.units(variant, sc); meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    cl = P16.grid(us); key = [(c[0], c[1], c[3], c[4]) for c in cl]
    f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
    stats = P16.stats_custom(us, cl, above_fn, cooldown=0, expire=expiry_days * DAY)
    tot, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, key, f1, m, budget))
    d = C.describe(tot)
    ev = []
    for u, m in zip(us, meta):
        c = chosen[int(m["fold"])]
        if c is None: continue
        ev += unit_events(u, tuple(c), event_types(events_of(m["cid"]), len(u["onsets"])), expiry_days)
    ev = pd.DataFrame(ev)
    return d, ev, tot
