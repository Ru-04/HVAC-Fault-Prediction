"""Horizon-parametrised labels, same semantics as src/dataset.py (horizon 14 d reproduces it exactly; see tests)."""
import numpy as np
from dataset import LONG_GAP, run_lengths, window_count
from evaluation import STEPS_PER_DAY, future_onset_label, onset_positions

COMMISSIONING_DAYS = 30
SEQ_BREAK = 4

def label_table(fault, is_gap, horizon_days=14, warmup_rows=COMMISSIONING_DAYS * STEPS_PER_DAY):
    """label (NaN = unknown), base_scored mask, onset row numbers. `fault` may hold NaN in gap rows."""
    fault = np.asarray(fault, dtype=float)
    is_gap = np.asarray(is_gap, dtype=bool)
    n, H = len(fault), int(horizon_days * STEPS_PER_DAY)
    f = np.nan_to_num(fault).astype(int)
    on = onset_positions(f)
    pos = future_onset_label(n, on, horizon=H) == 1
    hidden = window_count(run_lengths(is_gap) >= LONG_GAP, ahead=H) > 0
    past_end = np.arange(n) + H > n - 1
    known = pos | ~(hidden | past_end)
    label = np.where(known, pos.astype(float), np.nan)
    scored = (fault == 0) & ~is_gap & (np.arange(n) >= warmup_rows) & known
    return label, scored, on

def sequence_ok(is_gap, window_rows):
    """Rows whose trailing window (window_rows) holds no gap longer than SEQ_BREAK samples."""
    broken = window_count(run_lengths(np.asarray(is_gap, bool)) > SEQ_BREAK, behind=window_rows) > 0
    return ~np.asarray(is_gap, bool) & ~broken
