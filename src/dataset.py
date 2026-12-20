"""Target and chronological splits (docs/SCOPE.md section 4).

Everything here comes from the observed Fault column. No simulator metadata is read.

Label at time t: 1 if a new fault episode starts in (t, t + 14 days], 0 if it certainly does not,
and unknown if neither can be established. Unknown is never turned into 0.
"""

import numpy as np
import pandas as pd

from evaluation import HORIZON, STEPS_PER_DAY, future_onset_label, onset_positions

WARMUP = 7 * STEPS_PER_DAY      # the longest feature window; earlier rows lack history
LONG_GAP = STEPS_PER_DAY // 2   # 12 h: assumed long enough to hide a whole fault episode


def observed_fault(clean):
    """Fault column as integers, with gap rows (unknown) as 0. Only for locating onsets."""
    return clean["Fault"].fillna(0).astype(int).to_numpy()


def run_lengths(flag):
    """For each True row, the length of the unbroken run of True rows it belongs to."""
    flag = pd.Series(np.asarray(flag, dtype=bool))
    run = (flag != flag.shift()).cumsum()
    return np.where(flag, flag.groupby(run).transform("size"), 0)


def window_count(flag, ahead=0, behind=0):
    """How many True rows lie in (t, t + ahead] (ahead > 0) or in (t - behind, t] (behind > 0)."""
    total = np.concatenate([[0], np.cumsum(np.asarray(flag, dtype=int))])
    n = len(total) - 1
    here = np.arange(1, n + 1)
    if ahead:
        return total[np.minimum(here + ahead, n)] - total[here]
    return total[here] - total[np.maximum(here - behind, 0)]


def target_table(clean, splits):
    """One row per timestamp: split, fault (NaN in gaps), onset, label and which rows are scored.

    scored = inside a split, at least 14 days before its end (purge), not in a fault or a gap,
    after the warm-up, and with a known outcome.
    """
    n = len(clean)
    onset = np.zeros(n, dtype=bool)
    positions = onset_positions(observed_fault(clean))
    onset[positions] = True
    positive = future_onset_label(n, positions) == 1

    hidden = window_count(run_lengths(clean["is_gap"]) >= LONG_GAP, ahead=HORIZON) > 0
    past_end = np.arange(n) + HORIZON > n - 1          # the data ends before the window does
    known = positive | ~(hidden | past_end)

    split = pd.Series("", index=clean.index, dtype=object)
    in_purge = np.zeros(n, dtype=bool)
    for name, (start, end) in splits.items():
        inside = (clean.index >= start) & (clean.index < end)
        split[inside] = name
        in_purge |= inside & (clean.index >= pd.Timestamp(end) - pd.Timedelta(days=14))

    fault = clean["Fault"].astype("float").to_numpy()
    scored = ((split != "").to_numpy() & ~in_purge & (fault == 0) & ~clean["is_gap"].to_numpy()
              & (np.arange(n) >= WARMUP) & known)
    return pd.DataFrame({
        "split": split, "fault": fault, "onset": onset,
        "label": np.where(known, positive.astype(float), np.nan), "scored": scored,
    }, index=clean.index)
