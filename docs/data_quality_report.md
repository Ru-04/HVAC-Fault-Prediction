# Data quality report (M3), data version v2

Produced by `src/preprocessing.py` and `src/dataset_checks.py`. Full numbers: `outputs/metrics/dataset_checks_v2.json`.

## 1. Before and after

| Item | Raw | Cleaned |
|------|-----|---------|
| Rows | 52,216 | 52,416 (regular 15-minute grid) |
| Duplicate timestamps | 40 | 0 |
| Missing sensor cells | 1,407 | 0 outside gaps |
| Gap rows | 240 missing from file | 240 present, left empty, `Fault` unknown |

Minimum, maximum and standard deviation per sensor are under `quality` in the metrics file.

## 2. Decisions and reasons

Steps run in this order. Each uses only the current and earlier rows.

| Step | Rule | Reason |
|------|------|--------|
| Types | Parse timestamps; force numbers | Guards against text in numeric columns |
| Duplicates | Keep the first reading received | A later copy is not available at the time of the first |
| Gaps | Reindex to the 15-minute grid; keep rows empty; flag `is_gap` | Inventing hours or days of data would be fiction. Unknown `Fault` is not set to 0 |
| Invalid values | Wide fixed plausibility limits; remove | Physically impossible readings. Limits are assumptions, not equipment specifications |
| Frozen sensor | Flag at 8 identical readings; remove at 8 to 11, learned per sensor. Load or humidity at 100% is exempt | A sensor that repeats naturally needs stronger evidence. Saturation is real |
| Spikes | Distance from the previous 2 h median. Flag above 8 robust standard deviations; remove above the larger of that and twice the 99.9th percentile of training jumps | Catches isolated jumps without looking ahead; keeps plausible ones |
| Vibration spikes | Flagged, **kept** | Short bursts can be real equipment behaviour |
| Short holes | Forward fill up to 1 h | Sensors change slowly over an hour |
| Longer holes | Training median for that month and hour | Keeps the daily and seasonal level without using the future |
| Noise | Not smoothed | Rising variability is a fault signal. Rolling features handle noise later |

Run lengths, spike thresholds and medians are fitted on training rows only.

**Indicator columns** (causal, usable as features): `n_suspect_spike`, `n_suspect_frozen`, `n_imputed`: the number of sensors in that row that were flagged or filled.

**Why not IQR or modified Z-score on the whole column:** they judge a reading against all history, so they flag degradation itself. On training data a global IQR rule would flag:

| Sensor | Healthy rows | Degrading rows | Fault rows |
|--------|--------------|----------------|------------|
| Vibration | 0.17% | 8.6% | 33.6% |
| Supply air | 0.00% | 2.7% | 8.6% |
| COP | 0.00% | 0.33% | 6.2% |

## 3. How well the cleaner did

The corruption log is used for scoring only; the cleaner never reads it. Counts cover rows outside gaps, over the whole period.

| Injected issue | Cells | Removed | Flagged, kept | Not noticed |
|----------------|-------|---------|---------------|-------------|
| Invalid | 30 | 30 | 0 | 0 |
| Outlier | 60 | 58 | 2 | 0 |
| Frozen | 171 | 130 | 0 | 41 (first readings of an interval) |

**Good readings:** 7 wrongly removed, 201 flagged but kept.

**History:** the first submission removed 33 good readings. The rules above were changed after that audit and are scored on the same data, so the improvement is optimistic. Breakdown: [G2_review.md](G2_review.md), section 7, and `outputs/metrics/false_positives_*.csv` (from `python src/cleaning_audit.py`).

**Known weaknesses**
- A real sudden step larger than the spike threshold is removed for its first few readings. The 6 remaining spike removals are step edges of simulated sensor bias.
- For 6 of 9 sensors the flag and remove thresholds coincide.

**Imputation error for missing cells** (mean absolute error / sensor standard deviation): COP 0.09 / 0.37, load 2.2 / 12.5, power 13.5 / 77, supply air 0.18 / 0.52, vibration 0.12 / 0.24.

## 4. Class imbalance

| Split | Faults | `Fault = 1` rows | Scored rows | Positive (onset within 14 days) |
|-------|--------|------------------|-------------|---------------------------------|
| Train | 8 | 3.43% | 29,024 | 37.0% |
| Validation | 3 | 3.98% | 8,591 | 46.9% |
| Test | 3 | 4.13% | 8,688 | 46.4% |

The prediction label is far less imbalanced than the raw column. The scarce thing is **independent events**, not positive rows.
