"""Target, alert and metric definitions from docs/SCOPE.md sections 4 and 5."""

import numpy as np

STEPS_PER_DAY = 96
HORIZON = 14 * STEPS_PER_DAY
DAYS_PER_MONTH = 30.44


def onset_positions(fault, merge_steps=STEPS_PER_DAY):
    """Row numbers where an independent fault episode starts (episodes < 24 h apart are merged)."""
    active = np.flatnonzero(fault == 1)
    if len(active) == 0:
        return active
    return active[np.concatenate([[True], np.diff(active) > merge_steps])]


def future_onset_label(n_rows, onsets, horizon=HORIZON):
    """y[t] = 1 when an onset falls in (t, t + horizon]."""
    label = np.zeros(n_rows, dtype=int)
    for onset in onsets:
        label[max(0, onset - horizon) : onset] = 1
    return label


def alert_state(above, k=4, close_after=STEPS_PER_DAY, expire_after=HORIZON):
    """(rows where an alert starts, rows during which an alert is open).

    An alert opens after k samples above threshold, closes after 24 h below and expires after 14 days
    (a still-high score then notifies again). Jumps from event to event instead of walking every row.
    """
    above = np.asarray(above, dtype=bool)
    n = len(above)
    row = np.arange(n)
    run_above = row - np.maximum.accumulate(np.where(above, -1, row))       # consecutive rows above, up to here
    run_below = row - np.maximum.accumulate(np.where(above, row, -1))
    can_open, can_close = np.flatnonzero(run_above >= k), np.flatnonzero(run_below >= close_after)
    starts, state, position = [], np.zeros(n, dtype=bool), 0
    while True:
        i = np.searchsorted(can_open, position)
        if i == len(can_open):
            return starts, state
        start = int(can_open[i])
        j = np.searchsorted(can_close, start + 1)
        end = min(int(can_close[j]) if j < len(can_close) else n, start + expire_after)
        starts.append(start)
        state[start:end] = True
        position = end


def notifications(above, k=4, close_after=STEPS_PER_DAY, expire_after=HORIZON):
    """Start rows of alerts."""
    return alert_state(above, k, close_after, expire_after)[0]


def score_notifications(starts, onsets, fault, horizon=HORIZON):
    """Event-level results for one contiguous split.

    True alert: an onset follows within 14 days of its start. Duplicate: a second or later true alert
    for a fault already warned. Alerts in the last 14 days with no onset after them are undetermined.
    """
    n_rows = len(fault)
    leads, true_alerts = [], set()
    for onset in onsets:
        hits = [s for s in starts if 0 < onset - s <= horizon]
        true_alerts.update(hits)
        leads.append((onset - min(hits)) / STEPS_PER_DAY if hits else None)
    unmatched = [s for s in starts if fault[s] != 1 and s not in true_alerts]
    false = [s for s in unmatched if s + horizon <= n_rows]   # later ones are undetermined
    detected = [lead for lead in leads if lead is not None]
    return {
        "faults": len(onsets), "leads": [None if x is None else float(x) for x in leads],
        "detected": len(detected),
        "early": int(sum(lead >= 7 for lead in detected)),
        "late": int(sum(lead < 7 for lead in detected)),
        "missed": len(onsets) - len(detected),
        "mean_lead_days": float(np.mean(detected)) if detected else None,
        "median_lead_days": float(np.median(detected)) if detected else None,
        "alerts": len(starts), "true_alerts": len(true_alerts), "false_alerts": len(false),
        "duplicate_alerts": len(true_alerts) - len(detected), "undetermined_alerts": len(unmatched) - len(false),
        "false_alerts_per_month": len(false) / (n_rows / STEPS_PER_DAY / DAYS_PER_MONTH),
    }


def row_metrics(label, score, threshold):
    """Timestamp-level metrics over scored rows only."""
    label, predicted = np.asarray(label).astype(int), np.asarray(score) >= threshold
    tp = int((predicted & (label == 1)).sum())
    fp = int((predicted & (label == 0)).sum())
    fn = int((~predicted & (label == 1)).sum())
    tn = int((~predicted & (label == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def evaluate_alerts(score, threshold, k, fault, onsets):
    """Alerts for one contiguous split. Rows without a score (NaN) count as below the threshold."""
    above = np.nan_to_num(score, nan=-np.inf) >= threshold
    starts, state = alert_state(above, k)
    result = score_notifications(starts, onsets, fault)
    result["share_of_time_in_alert"] = float(state.mean())
    return result, starts, state


def operating_point(score, fault, onsets, label, scored, budget, ks=(4, 16, 48, 96), steps=200):
    """Threshold and persistence k chosen on one (validation) split.

    Most faults warned at least 7 days early within `budget` false alerts per month; ties go to the
    higher F1, then the higher threshold. If nothing qualifies, never alert.
    """
    values = score[~np.isnan(score)]
    grid = np.unique(np.quantile(values, np.linspace(0, 0.999, steps), method="nearest"))
    best_key, best = (-1, -1.0, -np.inf), (float(values.max()) + 1.0, ks[0])     # never alert
    usable = scored & ~np.isnan(score)
    for threshold in grid:
        f1 = row_metrics(label[usable], score[usable], threshold)["f1"]
        for k in ks:
            result = evaluate_alerts(score, threshold, k, fault, onsets)[0]
            if result["false_alerts_per_month"] > budget:
                continue
            if (result["early"], f1, threshold) > best_key:
                best_key, best = (result["early"], f1, threshold), (threshold, k)
    return {"threshold": float(best[0]), "k": int(best[1])}


def no_skill_baseline(onsets, fault, budgets=(0.5, 1.0)):
    """Chance level: notify every P days, ignoring all sensors, averaged over every start offset.
    P is the shortest whole number of days whose mean false alert rate fits the budget."""
    out, n = {}, len(fault)
    for budget in budgets:
        for days in range(14, 121):
            period = days * STEPS_PER_DAY
            runs = [score_notifications(list(range(offset, n, period)), onsets, fault)
                    for offset in range(0, period, STEPS_PER_DAY // 4)]
            false_rate = float(np.mean([r["false_alerts_per_month"] for r in runs]))
            if false_rate <= budget:
                out[f"budget_{budget}"] = {
                    "notify_every_days": days, "false_alerts_per_month": round(false_rate, 2),
                    "expected_detected": round(float(np.mean([r["detected"] for r in runs])), 1),
                    "expected_early": round(float(np.mean([r["early"] for r in runs])), 1)}
                break
    return out
