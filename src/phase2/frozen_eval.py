"""Scoring of FROZEN candidates on an arbitrary chiller set (pilot / stress / memoryless / final test). Nothing is fitted or tuned here:
models, reference parameters, thresholds, calibrators and hybrid coefficients all come from `frozen` (built from development data only).

frozen = {"candidates": [{"name", "kind": "model"|"rule"|"hybrid", "model": "rf", "rule": "calendar", "h": 14,
                          "alert": {"0.5": {"smoothing","threshold","k","close_h"}, "1.0": {...}},
                          "calibrator": {"a","b"} | None, "prevalence": float, "hybrid": {"coef","intercept","knots"}}, ...]}"""
import time
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score
from phase2 import alerts, metrics, baselines, fleet

def valmeta(items):
    return [{"cid": it["cid"], "label": {h: it["label"][h][it["offset"]:] for h in fleet.HORIZONS}, "scored": {h: it["scored"][h][it["offset"]:] for h in fleet.HORIZONS},
             "onsets": it["onsets"], "fault": it["fault_seg"], "n": it["seg_len"]} for it in items]

def _logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def hybrid_basis(days, logit, knots):
    d = np.nan_to_num(days, nan=0.0)
    return np.column_stack([logit] + [np.maximum(d - t, 0) / 10.0 for t in knots] + [d / 10.0])

def raw_scores(cand, items, chillers, models, cache):
    """list of per-item score arrays (aligned with item rows from `offset`). `cache` avoids re-predicting the same model."""
    kind = cand["kind"]
    if kind == "external":                      # scores produced elsewhere by an unchanged frozen artefact (e.g. the ORIGINAL models)
        return cand["_scores"]
    if kind == "rule":
        return [baselines.rule_scores(chillers[it["cid"]]["data"])[cand["rule"]][it["start_pos"]:] for it in items]
    key = f"{cand['model']}_h{cand['h']}"
    if key not in cache:
        t = time.perf_counter(); cache[key] = models[key].predict_items(items); cache[key + "_s"] = time.perf_counter() - t
    sc = cache[key]
    if kind == "model": return sc
    hy = cand["hybrid"]; out = []
    for it, s in zip(items, sc):
        cal = baselines.rule_scores(chillers[it["cid"]]["data"])["calendar"][it["start_pos"]:]
        o = np.full(len(s), np.nan, dtype="float32"); ok = ~np.isnan(s) & ~np.isnan(cal)
        z = hybrid_basis(cal[ok], _logit(s[ok]), hy["knots"]) @ np.array(hy["coef"]) + hy["intercept"]
        o[ok] = 1 / (1 + np.exp(-z)); out.append(o)
    return out

def calibrate(s, calib):
    if calib is None: return s
    return (1 / (1 + np.exp(-(calib["a"] * _logit(s) + calib["b"])))).astype("float32")

def operating_stats(items, meta, scores, h, op):
    units = []
    for it, m, s in zip(items, meta, scores):
        u = alerts.make_unit(0, it["cid"], s, m["fault"], m["onsets"][h], np.nan_to_num(m["label"][h]), m["scored"][h], h); units.append(u)
    rows, leads_out = np.zeros((len(units), len(alerts.STAT))), []
    for i, u in enumerate(units):
        row, leads, _, _ = alerts.evaluate_unit(u, op["threshold"], op["k"], op["close_h"], op["smoothing"], want_leads=True); rows[i] = row
        for o, l in zip(u["onsets"], leads): leads_out.append({"cid": u["chiller"], "onset_row": int(o), "lead_days": l})
    return units, rows, leads_out

def confusion(units, op):
    tp = fp = fn = tn = 0
    for u in units:
        m = u["scored"] & ~np.isnan(u["score"][op["smoothing"]]); y = u["label"][m] == 1; p = u["score"][op["smoothing"]][m] >= op["threshold"]
        tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum()); tn += int((~p & ~y).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}

def score_all(items, chillers, models, frozen, only=None):
    """Scores every frozen candidate. Computes NO metric. Returns ({name: (candidate, per-item scores)}, timing rows)."""
    cache, scored = {}, {}
    for cand in frozen["candidates"]:
        if only and cand["name"] not in only: continue
        scored[cand["name"]] = (cand, raw_scores(cand, items, chillers, models, cache))
    timing = [{"model": k[:-2], "inference_s": v, "rows": int(sum(len(i["X"]) - i["offset"] for i in items))} for k, v in cache.items() if k.endswith("_s")]
    return scored, timing

def slim_items(items):
    """The part of an item the metric step needs."""
    return [{"cid": it["cid"], "times": it["times"], "offset": it["offset"]} for it in items]

def metrics_all(items, meta, scored, event_types=None):
    """Row-level and event-level results from saved scores. Returns (summary rows, per-event rows, per-chiller rows)."""
    rows, ev_rows, ch_rows = [], [], []
    by_cid = {it["cid"]: it for it in items}
    for name, (cand, s_raw) in scored.items():
        h = cand["h"]
        y, s, c = metrics.pooled(meta, s_raw, h); r = metrics.row_summary(y, s)
        row = {"candidate": cand["name"], "kind": cand["kind"], "h": h, "rows": len(y), "prevalence": r["no_skill"], "ap": r["ap"], "lift": r["lift"], "auc": r["auc"]}
        if cand["kind"] not in ("rule", "external") and cand.get("calibrator") is not None:
            sc = [calibrate(x, cand["calibrator"]) for x in s_raw]; yc, scc, _ = metrics.pooled(meta, sc, h)
            cal = metrics.calibration(yc, scc, cand["prevalence"]); row.update({f"cal_{k}": v for k, v in cal.items()})
        if cand["kind"] != "rule" and cand.get("calibrator") is None and float(np.nanmax(s)) <= 1.0:
            row.update({f"raw_{k}": v for k, v in metrics.calibration(y, s, cand["prevalence"]).items()})
        rows.append(row)
        for b, op in cand["alert"].items():
            units, st, leads = operating_stats(items, meta, s_raw, h, op)
            sm = alerts.summarize(st, np.ones(len(units), bool)); cf = confusion(units, op)
            ls = [x["lead_days"] for x in leads if x["lead_days"] is not None]
            rows.append({"candidate": cand["name"], "kind": cand["kind"], "h": h, "budget": float(b), "mode": "frozen_operating_point", **{f"op_{k}": v for k, v in op.items()}, **sm, **cf,
                         **event_bootstrap(st), "mean_lead_days": float(np.mean(ls)) if ls else np.nan, "median_lead_days": float(np.median(ls)) if ls else np.nan})
            for l in leads:
                et = None
                if event_types is not None:
                    ev = event_types.get(l["cid"]); it = by_cid[l["cid"]]
                    if ev is not None:
                        t_on = it["times"][it["offset"] + l["onset_row"]] if it["offset"] + l["onset_row"] < len(it["times"]) else None
                        match = ev[ev["onset"] == t_on]; et = match["type"].iloc[0] if len(match) else None
                ev_rows.append({"candidate": cand["name"], "h": h, "budget": float(b), "cid": l["cid"], "onset_row": l["onset_row"], "lead_days": l["lead_days"], "fault_type": et,
                                "early": (l["lead_days"] is not None and l["lead_days"] >= h / 2.0)})
        for it, m, x in zip(items, meta, s_raw):
            mm = m["scored"][h] & ~np.isnan(x)
            if mm.sum() and 0 < np.nansum(m["label"][h][mm]) < mm.sum():
                ch_rows.append({"candidate": cand["name"], "h": h, "cid": it["cid"], "rows": int(mm.sum()), "prevalence": float(np.nanmean(m["label"][h][mm])),
                                "ap": float(AP(np.nan_to_num(m["label"][h][mm]), x[mm]))})
    return rows, ev_rows, ch_rows

def evaluate(items, chillers, models, frozen, event_types=None, only=None):
    """Returns (summary rows, per-event rows, per-chiller rows, timing rows, scored, meta)."""
    scored, timing = score_all(items, chillers, models, frozen, only)
    meta = valmeta(items)
    rows, ev_rows, ch_rows = metrics_all(items, meta, scored, event_types)
    return rows, ev_rows, ch_rows, timing, scored, meta

def _presort(y, s):
    order = np.argsort(-s, kind="stable"); so = s[order]
    return order, y[order], np.r_[np.flatnonzero(so[1:] != so[:-1]), len(so) - 1]      # last row of each tied-score block

def weighted_ap(pre, w):
    """Average precision with sample weights on a pre-sorted score vector (same value as sklearn's, without re-sorting per draw)."""
    order, ys, ends = pre; wo = w[order]
    tp = np.cumsum(wo * ys)[ends]; tot = np.cumsum(wo)[ends]
    if tp[-1] <= 0: return np.nan
    return float(np.sum(np.diff(tp / tp[-1], prepend=0.0) * (tp / np.maximum(tot, 1e-12))))

def paired_bootstrap(meta, scored, name, ref, h, n=10000, seed=0, stride=4):
    """Chiller-level paired bootstrap of AP(name) - AP(ref) on hourly-subsampled rows (rows within a chiller are not independent)."""
    ca, sa = scored[name][1], scored[ref][1]
    ys, a, b, cs = [], [], [], []
    for i, (m, x, z) in enumerate(zip(meta, ca, sa)):
        ok = m["scored"][h] & ~np.isnan(x) & ~np.isnan(z); idx = np.flatnonzero(ok)[::stride]
        ys.append(np.nan_to_num(m["label"][h][idx])); a.append(x[idx]); b.append(z[idx]); cs.append(np.full(len(idx), i))
    y, a, b = (np.concatenate(v).astype("float64") for v in (ys, a, b)); c = np.concatenate(cs); k = len(meta)
    pa, pb = _presort(y, a), _presort(y, b)
    pos = np.bincount(c, weights=y, minlength=k); cnt = np.bincount(c, minlength=k).astype(float)
    rng = np.random.default_rng(seed); d_ap, apa = np.full(n, np.nan), np.full(n, np.nan)
    for j in range(n):
        mult = np.bincount(rng.integers(0, k, k), minlength=k).astype(float); prev = (mult @ pos) / (mult @ cnt)
        if 0 < prev < 1:
            w = mult[c]; x = weighted_ap(pa, w); apa[j] = x - prev; d_ap[j] = x - weighted_ap(pb, w)
    d_ap, apa = d_ap[np.isfinite(d_ap)], apa[np.isfinite(apa)]
    point = np.ones(len(y))
    return {"candidate": name, "reference": ref, "h": h, "n_chillers": k, "draws": len(d_ap), "diff_point": weighted_ap(pa, point) - weighted_ap(pb, point),
            "lift_p5": float(np.percentile(apa, 5)), "lift_p95": float(np.percentile(apa, 95)), "diff_mean": float(d_ap.mean()),
            "diff_p5": float(np.percentile(d_ap, 5)), "diff_p95": float(np.percentile(d_ap, 95)), "share_diff_positive": float((d_ap > 0).mean())}

def event_bootstrap(rows, n=10000, seed=0):
    """Chiller-level bootstrap of the early-warned share and false alerts per chiller-month; `rows` = per-unit alert statistics."""
    g = lambda name: rows[:, alerts.STAT.index(name)]
    early, faults, false, months = g("early"), g("faults"), g("false"), g("scored_rows") / alerts.STEPS_PER_DAY / alerts.DAYS_PER_MONTH
    pick = np.random.default_rng(seed).integers(0, len(rows), (n, len(rows)))
    es = early[pick].sum(1) / np.maximum(faults[pick].sum(1), 1); fa = false[pick].sum(1) / np.maximum(months[pick].sum(1), 1e-9)
    return {"early_share_p5": float(np.percentile(es, 5)), "early_share_p95": float(np.percentile(es, 95)),
            "fa_p5": float(np.percentile(fa, 5)), "fa_p95": float(np.percentile(fa, 95))}
