# Preprocessing comparison (Phase 2)

## Methods
All state resets at each chiller; all parameters come from the chiller's own first 30 days; nothing uses later rows or the corruption log.

| Method | Description |
|---|---|
| P0 | original pipeline logic (`src/preprocessing.py`), calibrated on the commissioning window |
| P1 | per-sensor stuck-value run lengths and a trailing robust spike scale |
| P2 | P1 + past-only rolling-median imputation |
| P3 | P2 + missingness and gap-duration indicator columns |
| P4 | P3 + conditional imputation from the other sensors (fitted in commissioning) |

## Cleaning quality (24 development chillers, variant A, scored against the simulator's corruption log)
| Method | Stuck cells missed / flagged but kept / removed (of 3,969) | Spike cells missed (of 1,432) | Genuine readings altered (of 11.2 million) |
|---|---|---|---|
| P0 | 977 / 657 / 2,335 | 30 | 283 |
| P1 | 664 / 818 / 2,487 | 36 | 307 |
| P2–P4 | 664 / 1,111 / 2,194 | 36 | 307 |

All invalid (720) and missing (33,805) cells were handled by every method. Error on the degradation-carrying signals (COP, supply air,
vibration, power) is tiny and similar for all methods (`outputs/exp/metrics/x5_degradation_signal_development.csv`).
Figure: `outputs/exp/figures/p2_cleaning_quality.png`.

## Effect on the model (XGBoost, fixed default settings, mean AP lift over 4 folds)
| Method | Selected features (F3, 53) | Original 70 features | Enhanced features (109) |
|---|---|---|---|
| P0 | 0.350 | 0.356 | 0.337 |
| P1 | 0.347 | 0.343 | 0.342 |
| P2 | 0.343 | 0.347 | 0.346 |
| P3 | 0.343 | 0.347 | 0.342 |
| P4 | 0.343 | 0.347 | 0.342 |

All five methods score the same 134,168 validation rows. Source: `outputs/exp/metrics/prep_downstream_xgb_A.csv`.

## Conclusion
The improved methods miss fewer stuck-sensor values but alter slightly more genuine readings, and **none changes model performance beyond
noise** (differences at most 0.013, with opposite signs between feature sets). With the selected feature set P0 is highest. P0 is kept (decision D-034).
The comparison on the selected set was run after the models had first been trained; it did not change the choice.

The corruption here is injected at random by the simulator, so this says little about real sensor faults, which are correlated with equipment and site.
