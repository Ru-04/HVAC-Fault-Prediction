"""Target and alert definitions from docs/SCOPE.md sections 4 and 5.

Only what the Gate G2 diagnostics need. Model metrics are added in milestone M6.
"""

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


def notifications(above, k=4, close_after=STEPS_PER_DAY, expire_after=HORIZON):
    """Start rows of alerts: opens after k samples above threshold, closes after 24 h below,
    expires after 14 days (a still-high score then notifies again)."""
    starts, opened, run, below = [], None, 0, 0
    for i, is_above in enumerate(above):
        run = run + 1 if is_above else 0
        if opened is not None:
            below = 0 if is_above else below + 1
            if below >= close_after or i - opened >= expire_after:
                opened = None
        if opened is None and run >= k:
            opened, below = i, 0
            starts.append(i)
    return starts


def score_notifications(starts, onsets, fault, horizon=HORIZON):
    """Event-level results for one contiguous split."""
    n_rows = len(fault)
    leads = []
    for onset in onsets:
        hits = [s for s in starts if 0 < onset - s <= horizon]
        leads.append((onset - min(hits)) / STEPS_PER_DAY if hits else None)
    unmatched = [s for s in starts if fault[s] != 1 and not any(0 < o - s <= horizon for o in onsets)]
    false = [s for s in unmatched if s + horizon <= n_rows]   # later ones are undetermined
    detected = [lead for lead in leads if lead is not None]
    return {
        "faults": len(onsets), "leads": leads,
        "detected": len(detected),
        "early": sum(lead >= 7 for lead in detected),
        "mean_lead_days": float(np.mean(detected)) if detected else None,
        "false_alerts_per_month": len(false) / (n_rows / STEPS_PER_DAY / DAYS_PER_MONTH),
    }
