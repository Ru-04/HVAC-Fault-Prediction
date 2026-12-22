"""Metric definitions shared by every V5 evaluation. They are the definitions of phase3/src/v4/metrics_report.py (used for the Original and V4 numbers),
copied here because that script runs on import; tests/test_v5_pipeline.py checks that both give the same numbers on the same inputs.

Window level  one scored 15-minute row; label = a fault onset follows within 14 days; prediction = score at or above a threshold.
Alert level   the whole alert mechanism (threshold, k consecutive rows, close time, 7-day expiry); events and false alerts are counted per chiller.
Uncertainty   whole chillers are resampled (rows of one chiller are strongly correlated and are never resampled on their own).
"""
import numpy as np
from sklearn.metrics import average_precision_score as AP, precision_recall_curve, roc_auc_score as AUC

from phase2 import alerts

B_COUNT, B_RANK, STRIDE = 1000, 150, 4


def confusion_metrics(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(x, float) for x in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        precision, recall, specificity = tp / (tp + fp), tp / (tp + fn), tn / (tn + fp)
        f_beta = lambda b: (1 + b * b) * precision * recall / (b * b * precision + recall)
        return {"accuracy": (tp + tn) / (tp + fp + fn + tn), "precision": precision, "recall": recall, "specificity": specificity,
                "fpr": fp / (fp + tn), "fnr": fn / (fn + tp), "f1": f_beta(1), "f2": f_beta(2)}


def f1_threshold(y, s):
    precision, recall, thresholds = precision_recall_curve(y, s)
    return float(thresholds[int(np.argmax((2 * precision * recall / np.maximum(precision + recall, 1e-12))[:-1]))])


def window_rows(label, cases, threshold_kind, rng):
    """cases: one dict per chiller (chiller, group, y, s, pred, thr, optional fold). One result row for 'all' and one per group."""
    rows = []
    for group in ["all"] + sorted({c["group"] for c in cases}):
        cs = [c for c in cases if group == "all" or c["group"] == group]
        counts = np.array([[(c["pred"] & (c["y"] == 1)).sum(), (c["pred"] & (c["y"] == 0)).sum(), (~c["pred"] & (c["y"] == 1)).sum(), (~c["pred"] & (c["y"] == 0)).sum()] for c in cs])
        total = counts.sum(0)
        point = confusion_metrics(*total)
        y = np.concatenate([c["y"] for c in cs])
        s = np.concatenate([c["s"] for c in cs])
        row = {**label, "threshold_kind": threshold_kind, "group": group, "chillers": len(cs), "rows": int(len(y)), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
               "prevalence": float(y.mean()), "TP": int(total[0]), "FP": int(total[1]), "FN": int(total[2]), "TN": int(total[3]), **{k: float(v) for k, v in point.items()},
               "average_precision_pooled": float(AP(y, s)), "roc_auc_pooled": float(AUC(y, s)),
               "threshold_min": float(min(c["thr"] for c in cs)), "threshold_max": float(max(c["thr"] for c in cs))}
        if all("fold" in c for c in cs):
            row["average_precision_fold_mean"] = float(np.mean([AP(np.concatenate([c["y"] for c in cs if c["fold"] == k]), np.concatenate([c["s"] for c in cs if c["fold"] == k]))
                                                                for k in sorted({c["fold"] for c in cs})]))
        if len(cs) >= 5:
            picks = rng.integers(0, len(cs), (B_COUNT, len(cs)))
            t = counts[picks].sum(1)
            boot = confusion_metrics(t[..., 0], t[..., 1], t[..., 2], t[..., 3])
            for k in point:
                row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.nanpercentile(boot[k], [2.5, 97.5]))
            ys, ss = [c["y"][::STRIDE] for c in cs], [c["s"][::STRIDE] for c in cs]
            aps, aucs = [], []
            for pick in rng.integers(0, len(cs), (B_RANK, len(cs))):
                yy, sc = np.concatenate([ys[i] for i in pick]), np.concatenate([ss[i] for i in pick])
                aps.append(AP(yy, sc))
                aucs.append(AUC(yy, sc))
            row["average_precision_lo"], row["average_precision_hi"] = (float(x) for x in np.percentile(aps, [2.5, 97.5]))
            row["roc_auc_lo"], row["roc_auc_hi"] = (float(x) for x in np.percentile(aucs, [2.5, 97.5]))
        rows.append(row)
    return rows


def alert_rows(label, stat, groups, rng):
    """stat: array [chiller, alerts.STAT]; groups: group name per chiller."""
    ix = {k: alerts.STAT.index(k) for k in alerts.STAT}
    rows = []
    for group in ["all"] + sorted(set(groups)):
        sel = np.array([group == "all" or g == group for g in groups])
        st = stat[sel]

        def measures(a):
            t = a.sum(0) if a.ndim == 2 else a.sum(1)
            true = t[..., ix["detected"]] + t[..., ix["duplicate"]]
            return {"fault_detection": t[..., ix["detected"]] / t[..., ix["faults"]], "early_warning_ge7d": t[..., ix["early"]] / t[..., ix["faults"]],
                    "alert_precision": true / (true + t[..., ix["false"]]),
                    "false_alerts_per_chiller_month": t[..., ix["false"]] / (t[..., ix["scored_rows"]] / 96 / alerts.DAYS_PER_MONTH),
                    "time_in_alert": t[..., ix["alert_rows"]] / t[..., ix["rows"]]}

        point = measures(st)
        row = {**label, "group": group, "chillers": int(sel.sum()), "fault_events": int(st[:, ix["faults"]].sum()), "events_detected": int(st[:, ix["detected"]].sum()),
               "true_alerts": int((st[:, ix["detected"]] + st[:, ix["duplicate"]]).sum()), "false_alerts": int(st[:, ix["false"]].sum()), "alerts_total": int(st[:, ix["alerts"]].sum()),
               **{k: float(v) for k, v in point.items()}}
        if sel.sum() >= 5:
            boot = measures(st[rng.integers(0, sel.sum(), (B_COUNT, sel.sum()))])
            for k in point:
                row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.nanpercentile(boot[k], [2.5, 97.5]))
        rows.append(row)
    return rows
