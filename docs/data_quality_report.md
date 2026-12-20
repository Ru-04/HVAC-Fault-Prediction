# Data quality report (M3)

Produced by `src/preprocessing.py` and `src/dataset_checks.py`. Full numbers: `outputs/metrics/dataset_checks.json`.

## 1. Before and after

| Item | Raw | Cleaned |
|------|-----|---------|
| Rows | 52,216 | 52,416 (regular 15-minute grid) |
| Duplicate timestamps | 40 | 0 |
| Missing sensor cells | 1,407 | 0 outside gaps |
| Gap rows | 240 missing from file | 240 present, left empty, `Fault` unknown |

| Sensor | Raw min | Raw max | Raw std | Clean min | Clean max | Clean std |
|--------|---------|---------|---------|-----------|-----------|-----------|
| Outdoor_Temp_C | 0.58 | 46.44 | 4.44 | 13.8 | 38.4 | 4.43 |
| Indoor_Temp_C | 21.31 | 25.6 | 0.37 | 22.5 | 25.6 | 0.37 |
| Humidity_% | -999 | 139.15 | 13.45 | 31 | 99 | 10.74 |
| Chiller_Load_% | -22.28 | 134.67 | 12.50 | 27 | 100 | 12.48 |
| Supply_Air_Temp_C | -999 | 17.0 | 12.57 | 13.3 | 17.0 | 0.41 |
| Return_Air_Temp_C | 19.61 | 24.04 | 0.39 | 20.6 | 23.8 | 0.39 |
| Power_kW | -999 | 765.81 | 77.06 | 133 | 588 | 76.44 |
| COP | 0 | 22 | 0.38 | 3.3 | 6.04 | 0.36 |
| Vibration_mm_s | -1 | 2.77 | 0.25 | 0.01 | 2.77 | 0.25 |

## 2. Decisions and reasons

Steps run in this order. Each uses only the current and earlier rows.

| Step | Rule | Reason |
|------|------|--------|
| Types | Parse timestamps; force numbers | Guards against text in numeric columns |
| Duplicates | Keep the first reading received | A later copy is not available at the time of the first |
| Gaps | Reindex to the 15-minute grid; keep rows empty; flag `is_gap` | Inventing hours or days of data would be fiction. Unknown `Fault` is not set to 0 |
| Invalid values | Wide fixed plausibility limits, set to missing | Physically impossible readings. Limits are assumptions, not equipment specifications |
| Frozen sensor | 8 identical readings (2 h) | Noise makes long exact repeats unlikely |
| Spikes | Further than 8 robust standard deviations from the previous 2 h median (trailing Hampel style) | Catches isolated jumps without looking ahead |
| Vibration spikes | Flagged, **kept** | Short bursts can be real equipment behaviour |
| Short holes | Forward fill up to 1 h | Sensors change slowly over an hour |
| Longer holes | Training median for that month and hour | Keeps the daily and seasonal level without using the future |
| Noise | Not smoothed | Rising variability is a fault signal. Rolling features handle noise later |

Spike scales and medians are fitted on training rows only.

**Why not IQR or modified Z-score on the whole column:** they judge a reading against all history, so they flag degradation itself. On training data a global IQR rule would flag:

| Sensor | Healthy rows | Degrading rows | Fault rows |
|--------|--------------|----------------|------------|
| Vibration | 0.21% | 7.1% | 31.4% |
| Supply air | 0.33% | 8.2% | 27.5% |
| COP | 0.01% | 0.39% | 8.8% |

## 3. How well the cleaner did

The corruption log is used here for scoring only; the cleaner never reads it. Thresholds were set before scoring and were not tuned on these results. Counts cover rows outside gaps, over the whole period.

| Injected issue | Cells | Removed | Note |
|----------------|-------|---------|------|
| Invalid | 30 | 30 | |
| Outlier | 60 | 59 | 1 vibration spike kept by design |
| Frozen | 171 | 130 | The first 7 readings of an interval cannot be detected causally |

**Good readings wrongly removed:** 33 (15 as spikes, 18 as frozen). All 15 spike removals were during a disturbance, degradation or fault, mostly indoor and return temperature. The count is very small, but the clustering is a real weakness of the rule.

**Imputation error for missing cells** (mean absolute error against sensor standard deviation): COP 0.09 / 0.36, load 2.2 / 12.5, power 14 / 76, supply air 0.20 / 0.41, vibration 0.12 / 0.25.

## 4. Class imbalance

| Split | Faults | `Fault = 1` rows | Scored rows | Positive (onset within 14 days) |
|-------|--------|------------------|-------------|---------------------------------|
| Train | 8 | 3.43% | 29,024 | 37.0% |
| Validation | 3 | 3.98% | 8,591 | 46.9% |
| Test | 3 | 4.13% | 8,688 | 46.4% |

The prediction label is far less imbalanced than the raw column. The scarce thing is **independent events**, not positive rows.
