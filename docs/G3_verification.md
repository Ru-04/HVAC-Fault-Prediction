# Gate G3: verification before test evaluation

**Result: all checks passed.** Written by `python src/verify_g3.py` on 2026-12-20 22:06.
G3 was pre-authorised by the user on 2026-12-20, on condition that the essential checks pass.

| Check | Result | Evidence |
|-------|--------|----------|
| Frozen files match their checksums | Pass | 25 models, data, config and code files |
| Model development holds no test rows | Pass | last row used 2027-03-13 23:45:00, test starts 2027-03-14 00:00:00 |
| Future readings cannot change earlier scores | Pass | all test readings altered; largest change in any validation score 5.0e-07 across 13 approaches |
| Thresholds come from validation only | Pass | recomputed with altered test readings: 28 operating points, 0 differ [] |
| Splits are chronological and label windows stay inside their split | Pass | train 2026-01-08 to 2026-11-10, val 2026-11-25 to 2027-02-24, test 2027-03-14 to 2027-06-16 |
| Targets align with their inputs | Pass | label = onset within (t, t+14d] on all 40248 known rows; 500 random LSTM sequences of 192 steps end on their target row |
| No simulator metadata reaches the models | Pass | 70 distinct input features, all in the feature dictionary; metadata references in pipeline code: none |
| Saved models load and expect the frozen feature lists | Pass | 9 of 9 models |
| All test files pass | Pass | environment: 4 passed in 8.55s; frozen: 3 passed in 0.02s; generation: 7 passed in 3.93s; data_versions: 10 passed in 5.38s; preprocessing: 8 passed in 4.48s; diagnostics: 4 passed in 4.94s; alerts: 6 passed in 0.19s; features: 8 passed in 6.60s; models: 6 passed, 1 skipped in 1.67s |

## Frozen operating points (chosen on validation)

Validation positive share: 0.488. It has 3 faults, so every number here is coarse.

| Approach | Average precision | Budget | Threshold | k | Early | Detected | False alerts / month | Time in alert |
|---|---|---|---|---|---|---|---|---|
| rf, all | 0.814 | 0.5 | 0.599 | 16 | 2 of 3 | 3 | 0.28 | 27% |
| rf, all | 0.814 | 1.0 | 0.155 | 48 | 3 of 3 | 3 | 0.84 | 82% |
| rf, no_ratio | 0.784 | 0.5 | 0.612 | 4 | 2 of 3 | 3 | 0.28 | 31% |
| rf, no_ratio | 0.784 | 1.0 | 0.156 | 48 | 3 of 3 | 3 | 0.84 | 82% |
| rf, no_load | 0.794 | 0.5 | 0.521 | 96 | 1 of 3 | 3 | 0.28 | 29% |
| rf, no_load | 0.794 | 1.0 | 0.458 | 48 | 3 of 3 | 3 | 0.84 | 47% |
| xgb, all | 0.823 | 0.5 | 0.771 | 4 | 2 of 3 | 3 | 0.28 | 26% |
| xgb, all | 0.823 | 1.0 | 0.045 | 48 | 3 of 3 | 3 | 0.84 | 92% |
| xgb, no_ratio | 0.833 | 0.5 | 0.417 | 96 | 2 of 3 | 3 | 0.28 | 40% |
| xgb, no_ratio | 0.833 | 1.0 | 0.038 | 48 | 3 of 3 | 3 | 0.84 | 94% |
| xgb, no_load | 0.837 | 0.5 | 0.653 | 4 | 3 of 3 | 3 | 0.28 | 34% |
| xgb, no_load | 0.837 | 1.0 | 0.199 | 96 | 3 of 3 | 3 | 0.84 | 64% |
| lstm, all | 0.818 | 0.5 | 0.688 | 96 | 2 of 3 | 3 | 0.00 | 35% |
| lstm, all | 0.818 | 1.0 | 0.688 | 96 | 2 of 3 | 3 | 0.00 | 35% |
| lstm, no_ratio | 0.802 | 0.5 | 0.673 | 96 | 2 of 3 | 3 | 0.28 | 37% |
| lstm, no_ratio | 0.802 | 1.0 | 0.041 | 96 | 3 of 3 | 3 | 0.84 | 66% |
| lstm, no_load | 0.748 | 0.5 | 0.269 | 96 | 3 of 3 | 3 | 0.28 | 50% |
| lstm, no_load | 0.748 | 1.0 | 0.228 | 96 | 3 of 3 | 3 | 0.56 | 55% |
| vibration threshold | 0.634 | 0.5 | 1.040 | 16 | 1 of 3 | 3 | 0.28 | 35% |
| vibration threshold | 0.634 | 1.0 | 0.899 | 96 | 3 of 3 | 3 | 0.84 | 77% |
| COP threshold | 0.601 | 0.5 | -4.643 | 4 | 1 of 3 | 3 | 0.28 | 34% |
| COP threshold | 0.601 | 1.0 | -4.799 | 96 | 3 of 3 | 3 | 0.84 | 43% |
| supply temperature threshold | 0.706 | 0.5 | 15.169 | 16 | 1 of 3 | 1 | 0.28 | 21% |
| supply temperature threshold | 0.706 | 1.0 | 14.274 | 96 | 3 of 3 | 3 | 0.84 | 75% |
| output per load threshold | 0.729 | 0.5 | -24.326 | 96 | 1 of 3 | 3 | 0.28 | 27% |
| output per load threshold | 0.729 | 1.0 | -24.588 | 96 | 3 of 3 | 3 | 0.84 | 42% |
| always alert | 0.488 | 0.5 | 2.000 | 4 | 0 of 3 | 0 | 0.00 | 0% |
| always alert | 0.488 | 1.0 | 1.000 | 48 | 2 of 3 | 3 | 0.84 | 95% |

**Warning: near-permanent alerts.** These operating points keep an alert open more than 60% of the time, so their event results say little (an alert that re-opens every 14 days stays within the false alert count). They follow from the approved selection rule and are kept: rf, all at 1.0: 82%; rf, no_ratio at 1.0: 82%; xgb, all at 1.0: 92%; xgb, no_ratio at 1.0: 94%; xgb, no_load at 1.0: 64%; lstm, no_ratio at 1.0: 66%; vibration threshold at 1.0: 77%; supply temperature threshold at 1.0: 75%; always alert at 1.0: 95%.

**Model recommended on validation** (most early warnings at 0.5, then average precision), named before any test score: `xgb`.

## What these checks do not cover

- Features were designed by people who know how the simulator works.
- Some validation and test readings were inspected while the cleaning rules were refined (see G2_review.md, section 7).
- Validation is used for early stopping, configuration and thresholds, so validation results are optimistic.
