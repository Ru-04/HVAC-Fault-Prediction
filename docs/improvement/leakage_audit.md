# Leakage audit (Phase 2)

## 1. Detectors and mutation testing (`src/phase2/leakage_suite.py`, `experiments/diagnostics/leakage_mutations.py`)
Each detector is tested two ways: it must stay silent on the clean pipeline and fire on a deliberately planted defect.
Result: **15 of 16 planted defects detected, 0 false alarms** (`outputs/exp/metrics/x1_leakage_mutations.csv`).

| Detector | What it checks | Planted defects it caught |
|---|---|---|
| D1 causality | a feature at time t does not change when rows after t change | future rolling mean, centred window, look-ahead by one step, backward fill on the feature table, future label written into a feature, days-to-next-onset |
| D3 label proxy | no single feature predicts the label almost perfectly (AUC ≥ 0.95) | label written into `is_weekend`, shifted label, days-to-next-onset |
| D4 metadata mirror | no feature mirrors hidden simulator truth (\|r\| > 0.9) | hidden degradation, fault type, current fault flag |
| D5 fit boundary | fitted references/scalers ignore rows outside the training partition | reference fitted on all rows |
| D10 selection invariance | feature selection does not change when held-out labels change | selection using held-out rows |
| D6 purge | 14-day gap between training labels and validation | no purge |
| D7 lifecycle | one fault episode never sits in two partitions | episode split |
| D8 final access | no source file outside a documented list even names a sealed set | development code naming it |

The one undetected case (M03, backward fill of sensor gaps *before* features) is an **equivalent mutant**: gap rows are blanked after feature
construction, so it changes no model input. The variant that does change inputs (M03b) is detected. D9 (chiller isolation) is exercised by the fleet tests.

## 2. Controls in the Phase-2 protocol
| Risk | Control | Test |
|---|---|---|
| Same chiller in training and validation | rotation: each fold validates on 6 chillers it never trained on | `test_fold_isolation_and_purge` |
| Future information in training | training rows end 14 days before the cut; episodes beginning after the cut are removed entirely | same |
| Healthy reference learned from validation chillers | reference fitted on training chillers and time only | `test_reference_fit_ignores_held_out_chillers` |
| Future information in cleaning/features | every window is trailing; per-chiller calibration uses its first 30 days, which are never scored | `test_cleaning_is_causal_and_chiller_local`, `test_fleet_features_are_causal` |
| Simulator truth used as input | metadata is read only for scoring and diagnostics | D4 |
| Sealed-set contamination | SHA-256 seal, read-only; every Phase-2 loader refuses sealed sets; only `final_test.py` can open them, after the freeze and under its own lock; published results cannot be produced twice | `tests/test_phase2_guard.py`, `test_final_test_dataset_untouched_and_not_referenced` |
| Future maintenance information in the calendar rule | counts from the last fault row at or before the prediction time; changing or removing later rows changes nothing | `tests/test_phase2_calendar.py` |

## 3. Remaining sources of optimism (not leakage, but stated)
1. **Selection on the reporting folds.** Feature set, hyper-parameters and alert thresholds were chosen on the same out-of-fold scores that are reported. Nested alert results and the single final test address this; row-level AP on development data is slightly optimistic.
2. **Calendar predictability.** Fault onsets 30–70 days apart make "days since the last fault" a strong predictor. It is not leakage (the last fault is past information) but it is a property of the simulator, not of sensors.
3. **Procedural isolation.** The same machine and account hold development and final data. The guard covers the project's loaders; a new script that opens the files directly would not be blocked (details in `decisions_review.md`, section 3).

## 4. Original (Phase-1) benchmark diagnostics
* `Power × COP / Load` equals available capacity in the original simulator (`src/generate_data.py`, load definition), so the `output_per_load` features carry hidden-capacity information. Variant B removes this and ML results change by < 0.01.
* Blocked adversarial AUC (can a model tell the periods apart?): train vs validation 0.65, train vs test 0.47, validation vs test 0.56. The earlier 0.67–0.69 from random-row cross-validation was inflated; environmental shift is a weak explanation of the original validation-to-test drop.
* A 30-day horizon would label about 81 % (train) and 98 % (validation, test) of existing rows positive; an earlier statement of "about 80 %" was wrong for validation and test.
