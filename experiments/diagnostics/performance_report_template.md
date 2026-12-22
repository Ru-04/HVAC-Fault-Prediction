# Consolidated model performance report, Phase 2

Date: 2026-12-21. Branch `improvement/phase2`. **All data are synthetic.** Every figure is computed from saved result files (paths under each section).
**The two sealed test sets have not been scored**; no figure in this report comes from them.

This file is built by `experiments/diagnostics/performance_report_tables.py` from `performance_report_template.md`. Edit the template, not this file.

## Summary

Validation uses the 24 development chillers (243 fault events; 119 fall in the validation windows). The development-side tests use 48 further chillers. The 16 sealed chillers are unscored.

14-day horizon, load variant A, validation (no-skill AP 0.296):

| Model | AP | ROC-AUC | Precision | Recall | F1 | Brier | Faults detected | Warned >= 7 d early | False alerts / chiller-month |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.667 | 0.808 | 0.574 | 0.685 | 0.624 | 0.153 | 81% | 42% | 0.47 |
| XGBoost | 0.649 | 0.808 | 0.546 | 0.689 | 0.602 | 0.158 | 67% | 29% | 0.46 |
| Logistic regression | 0.611 | 0.787 | 0.507 | 0.704 | 0.587 | 0.163 | 80% | 34% | 0.48 |
| LSTM | 0.587 | 0.744 | 0.485 | 0.649 | 0.553 | 0.174 | 61% | 24% | 0.45 |
| Rule: days since last fault | 0.775 | 0.885 | 0.594 | 0.755 | 0.653 | - | 79% | 33% | 0.38 |
| Rule: vibration | 0.475 | 0.634 | 0.307 | 0.830 | 0.439 | - | 52% | 15% | 0.50 |

* **No model has a demonstrated meaningful advantage.** None warns at least 7 days early for half of the faults within 0.5 false alerts per chiller-month (section 13.1).
* **Random Forest leads the sensor models at 14 days, narrowly.** At 3 and 7 days logistic regression equals or beats it on validation (section 7).
* **Counting days since the last fault beats every sensor model on regularly spaced faults** and falls to nearly no skill on irregular ones (AP 0.232 against 0.200). Its lead comes from how the simulator spaces faults.
* **The new models rank risk better than the original ones** on the same chillers in all 30 comparisons, by 0.09 to 0.33 AP (section 8.1).
* **What helped:** history features (lift +0.03 to +0.09) and, by inference, training on many chillers. Tuning, cleaning, class weighting and ensembles moved results by about 0.01 or less.
* **Alert thresholds do not carry over to changed conditions.** On the stress set XGBoost detects 7% of faults and logistic regression 12% (variant A), although their ranking holds up much better.

## How to read the tables

| Term | Meaning |
|---|---|
| AP, average precision | How well rows are ranked by risk. Its value with no skill equals the share of positive rows, so compare it with "No-skill AP" |
| Lift | AP minus no-skill AP |
| Label | A new fault starts within the horizon (3, 7 or 14 days). Rows during a fault, recovery, gaps and the first 30 days are not scored |
| Precision, recall, F1 | Per 15-minute row, at the threshold that maximises F1 on development out-of-fold scores (never on the data being reported) |
| Brier | Squared error of the probability; lower is better. Sigmoid calibrated for the four model families; raw probability for the hybrid and the original models; none for rules |
| Detected | An alert opened within the horizon before the fault started |
| Warned >= half horizon early | The measure fixed in the plan (7 days for the 14-day horizon) |
| Warned >= 7 d early | Lead of at least 7 days. It cannot happen at 3 days, and at 7 days only if the alert opens exactly 7 days ahead |
| False alerts / chiller-month | Alerts with no fault following, per month of scored time. The limit is 0.5 |
| Alert precision | True alerts / (true + false alerts) |

In training and validation rows each metric is the mean of the 4 folds, so F1 need not equal the F1 of the mean precision and recall. Fault events and alerts are summed over folds (or replicates); training periods overlap, so an event can be counted in more than one fold.

| Data name | What it is |
|---|---|
| Training | Fold models on the 15 chillers per fold that all four model families were fitted on, before the cut (in-sample) |
| Validation | Fold models on the 6 held-out chillers after the cut, mean of 4 folds (events summed) |
| Pilot, Replicates, Stress, Memoryless, Irregular | **Development-side tests:** models refitted on all 24 development chillers, frozen, then applied to separate non-sealed fleets |

Training and validation alerts use a threshold chosen on the other three folds. Test fleets use the frozen threshold. Full detail for every model, all nine rules and both alert budgets: `outputs/exp/perf/rows_A.csv`, `rows_B.csv`, `events_A.csv`, `events_B.csv`.

The training figures are new for this report: the fold models were refitted with the selected settings, seed 42, and nothing was retuned. The refits reproduce the saved validation results:

{{checks}}

## 1. Dataset sizes

Source: `outputs/exp/perf/sizes_A.csv`, `sizes_B.csv`; `data/fleet_v3/<set>/manifest.json`; `experiments/registry/final_seal*.json`. Rows are 15-minute observations.

### 1.1 Phase-2 sets

{{set_sizes}}

For the sealed sets only the counts recorded at sealing are shown; scored rows and positive shares would require reading them.

### 1.2 Development folds

Fold k trains on 18 chillers before the cut (with a 14-day purge) and validates on the other 6 after it. Trees and logistic regression are fitted on every 4th row. XGBoost and the LSTM keep 3 of the 18 for early stopping, and the LSTM uses half of the remaining sequences.

{{fold_sizes}}

The final frozen models were fitted on all 24 development chillers (XGBoost and LSTM: 21, plus 3 for early stopping).

### 1.3 Original Phase-1 data (one chiller)

| Split | Rows | Scored rows | Positive share | Fault episodes |
|---|---|---|---|---|
| Training | 31,488 | 29,024 | 37.0% | 8 |
| Validation | 10,464 | 8,591 | 46.9% | 3 |
| Test | 10,464 | 8,688 | 46.4% | 3 |

Source: `outputs/metrics/dataset_checks_v2.json`.

## 2. Validation designs

### 2.1 Chronological folds with unseen chillers (14 days)

Each validation fold is both later in time and on chillers not used for training. Cuts: 2026-06-01, 09-01, 12-01 and 2027-03-01. Source: `outputs/exp/perf/rows_A.csv`, `rows_B.csv`.

Variant A:

{{fold_ap_A}}

Variant B:

{{fold_ap_B}}

### 2.2 Unseen chillers against later time

One model per fold, scored three ways. Source: `outputs/exp/metrics/generalisation_A.csv`, `generalisation_B.csv`. Unseen chillers under changed operating conditions are the stress set (section 12).

Variant A:

{{generalisation_A}}

Variant B:

{{generalisation_B}}

### 2.3 Event-grouped validation

**No separate event-grouped cross-validation was run.** What protects events is the split rule: one fault episode is never divided between training and validation, episodes starting after the cut are removed from training, and a test checks this (`leakage_audit.md`). The only analysis that regroups by event is on the **original Phase-1 data**: average precision after leaving out one fault event at a time.

| Original data split | Model | AP, all events | AP leaving out event 1 / 2 / 3 | Spread |
|---|---|---|---|---|
| Validation | RF | 0.814 | 0.819 / 0.743 / 0.756 | 0.071 |
| Validation | XGBoost | 0.823 | 0.814 / 0.753 / 0.768 | 0.071 |
| Validation | LSTM | 0.818 | 0.725 / 0.730 / 0.874 | 0.094 |
| Test | RF | 0.562 | 0.541 / 0.514 / 0.404 | 0.158 |
| Test | XGBoost | 0.527 | 0.519 / 0.418 / 0.395 | 0.131 |
| Test | LSTM | 0.635 | 0.651 / 0.626 / 0.393 | 0.242 |

With only three events per split, removing one moves AP by up to 0.24: the original one-chiller scores could not separate the models. Source: `outputs/exp/metrics/x1_leave_one_event_out.csv`.

### 2.4 Independent seeds: model seed

Source: `outputs/exp/metrics/seeds_model_A.csv`, `seeds_model_B.csv`. Logistic regression is deterministic.

Variant A:

{{seeds_A}}

Variant B:

{{seeds_B}}

### 2.5 Independent seeds: three replicate fleets

Three fleets of 8 chillers from master seeds 8001-8003, frozen models, 14 days. Source: `outputs/exp/perf/rows_*.csv`, `events_*.csv`.

Variant A:

{{replicates_A}}

Variant B:

{{replicates_B}}

## 3-6. Training, validation and development-test metrics, 14-day horizon, both load variants

Variant B expresses load as a share of rated capacity instead of available capacity.

### Row level, variant A

{{rows_A14}}

### Alerts at the 0.5 budget, variant A

{{events_A14}}

### Row level, variant B

{{rows_B14}}

### Alerts at the 0.5 budget, variant B

{{events_B14}}

### What the 14-day tables show

* **Training against validation (AP gap, variant A / B):** Random Forest 0.220 / 0.218, XGBoost 0.141 / 0.145, LSTM 0.058 / 0.052, logistic regression 0.024 / 0.023. The tree models fit their training chillers far better than unseen ones.
* **Development-side tests agree with validation.** On the pilot and replicates each sensor model's AP is within 0.04 of its validation AP, except the LSTM in variant B on the replicates (0.07 lower).
* **Detection is much easier than early warning.** At 0.5 false alerts, validation detection is 61-81% (variant A) but only 24-42% of faults are warned at least 7 days early. Even at a budget of 1.0 (appendix) the sensor models warn only 34-46% early (B: 35-47%), still below 50%.
* **Variant B against A:** AP differs by 0.015 or less on validation. Alert figures differ more and in both directions.
* **The 0.5 limit can be exceeded on new chillers,** because the threshold is frozen from development: LSTM variant B on the pilot raises 0.79, and the hybrid on the irregular set 1.11.

## 7. Prediction horizons of 3 and 7 days

The settings were selected at 14 days and reused at 3 and 7 days. The hybrid exists only at 14 days. Positive shares differ by horizon, so compare lift (AP minus no-skill), not AP.

### What changes at 3 and 7 days

Validation lift (AP minus no-skill), variant A / B:

| Model | 3 days | 7 days | 14 days |
|---|---|---|---|
| Random Forest | 0.376 / 0.368 | 0.426 / 0.421 | 0.371 / 0.369 |
| XGBoost | 0.345 / 0.329 | 0.385 / 0.390 | 0.353 / 0.342 |
| Logistic regression | 0.398 / 0.381 | 0.413 / 0.413 | 0.315 / 0.317 |
| LSTM | 0.317 / 0.328 | 0.366 / 0.364 | 0.290 / 0.305 |
| Rule: days since last fault | 0.290 | 0.426 | 0.479 |

* Logistic regression is ahead of Random Forest at 3 days and close behind at 7.
* At 3 days all four sensor models beat the days-since-last-fault rule; at 7 days they are level with it or behind, and at 14 days it is far ahead. No significance test was run at 3 or 7 days.
* Shorter horizons do not solve early warning. Warned at least half the horizon early on validation: 19-28% of faults at 7 days and 15-27% at 3 days.
* XGBoost variant B at 3 days has a threshold that does not transfer: 0.37 false alerts on validation, 1.40 on the pilot, 0.95 on the replicates.

### 7 days, row level, variant A

{{rows_A7}}

### 7 days, alerts, variant A

{{events_A7}}

### 7 days, row level, variant B

{{rows_B7}}

### 7 days, alerts, variant B

{{events_B7}}

### 3 days, row level, variant A

{{rows_A3}}

### 3 days, alerts, variant A

{{events_A3}}

### 3 days, row level, variant B

{{rows_B3}}

### 3 days, alerts, variant B

{{events_B3}}

## 8. Original against improved models

### 8.1 Same evaluation data (the like-for-like comparison)

The original Phase-1 models (trained on one chiller, their own cleaning, features and thresholds, unchanged) and the Phase-2 models applied to the same chillers. 14 days. There is no original logistic regression model. Original Brier is for the raw probability, new Brier for the calibrated one.

Variant A:

{{original_A}}

Variant B:

{{original_B}}

### What the like-for-like comparison shows

* In all 30 comparisons (5 data groups, 3 models, 2 variants) the new model has higher AP and ROC-AUC and lower Brier. F1 is higher in 28; the two exceptions are XGBoost on the stress set. Part of the Brier gain is calibration.
* **The early-warning columns are not at equal alarm rates.** The original models keep the thresholds set on their one chiller and raise 0.37 to 1.59 false alerts per chiller-month in these rows, against 0.00 to 0.79 for the new ones (fewer in 28 of the 30). With more alarms an original model sometimes warns early more often (Random Forest variant A on the pilot: 49% at 0.81 against 38% at 0.34). No comparison at matched alarm rates was run.
* **Source of the gain (an inference, not isolated by a controlled run):** feature set, settings and cleaning each change results by little inside the Phase-2 pipeline (section 9), so most of it probably comes from the training data: 24 chillers and 245 fault events instead of one chiller and 8 episodes.

### 8.2 Original models on their own data (context only, not comparable with anything above)

Source: `models/frozen.json`, `outputs/metrics/test_results.csv`, `outputs/exp/metrics/x1_in_vs_out_of_sample.csv`. The Phase-2 models were **not** run on the original one-chiller data, so there is no comparison there.

{{phase1}}

## 9. Experiment results

All development folds, 14 days, mean AP lift unless stated.

### 9.1 Feature sets (default settings)

Source: `outputs/exp/metrics/s1_featureset_bykind_A.csv`, `_B.csv`. Definitions: `feature_inventory.md`.

{{feature_sets}}

The registered rule chose the smallest set within 0.01 of the best mean: 53 features (`F3_historical`).

### 9.2 Hyperparameter search

Source: `outputs/exp/metrics/s2_search_A.csv`, `_B.csv`, `s2l_search_A.csv`, `_B.csv`.

{{search}}

LSTM configurations (9 raw sensor inputs):

{{lstm_search}}

### 9.3 Preprocessing (XGBoost, default settings, variant A)

Source: `outputs/exp/metrics/prep_downstream_xgb_A.csv`, `x5_cleaning_quality_development.csv`.

{{preprocessing}}

### 9.4 Ensembles

Source: `outputs/exp/metrics/model_ensembles.csv`, `rule_ensemble_A.csv`, `rule_ensemble_B.csv`. Weights chosen on the other folds.

{{ensembles}}

### 9.5 Adding days since the last fault to Random Forest (diagnostic)

{{hybrid}}

### 9.6 Training coverage

Source: `outputs/exp/metrics/coverage_A.csv`.

{{coverage}}

### 9.7 Calibration (validation folds)

Source: `outputs/exp/metrics/calib_*.csv`.

{{calibration}}

## 10. What improved, what had no effect, what reduced performance

Rule applied to every row, from per-fold lift: **improved** or **reduced** needs a mean change of at least 0.01 and the same direction in at least 3 of 4 folds; everything else is **no clear effect**. Seed-to-seed variation is up to 0.004 for Random Forest, 0.036 for XGBoost and 0.029 for the LSTM, so small changes for the last two should be read with that in mind. Sources: `outputs/exp/metrics/oof_development_*.csv` and the files of section 9.

{{ledger}}

Read the marks against seed variation: only the history features, days since the last fault and the harmful 32-unit LSTM in variant B are clearly larger than it. The other rows marked improved or reduced are marginal.

The largest change is not in this table because it is measured on the test fleets: training on 24 chillers instead of one (section 8.1).

## 11. Why Random Forest leads and why the LSTM does not do better

### Random Forest

The lead is narrow. Lift of Random Forest minus lift of XGBoost, 14 days:

| Variant | Validation | Pilot | Replicates | Stress | Memoryless | Irregular |
|---|---|---|---|---|---|---|
| A | +0.018 | +0.032 | +0.010 | -0.011 | +0.023 | +0.029 |
| B | +0.027 | +0.021 | +0.022 | +0.026 | +0.020 | +0.033 |

It is ahead of XGBoost in 3 of 4 validation folds (variant A) and 4 of 4 (variant B), and ahead of logistic regression in all folds at 14 days.

Measured in its favour:

* It gained most from the history features: +0.087 lift, against +0.071 for XGBoost and +0.034 for logistic regression (variant A).
* It is the steadiest: standard deviation across model seeds 0.002, against 0.009 for XGBoost (0.020 in variant B) and 0.016 for the LSTM.

Measured and **not** the explanation:

* Less overfitting: it has the largest training-to-validation gap (0.22).
* Tuning: the selected settings add 0.005.
* XGBoost holding three chillers back for early stopping: training it on all 24 adds 0.007, no clear effect.

**Hypothesis, not tested:** averaging many separately grown trees copes better than boosting with the noise in a few hundred fault events.

### LSTM

* **On equal inputs it is not worse.** Given the 9 raw sensor signals, Random Forest, XGBoost and logistic regression reach lifts of 0.279, 0.280 and 0.276, and the LSTM 0.290 (variant B: 0.284, 0.281, 0.284 against 0.305). The other three were at default settings here; the LSTM was chosen from 6 configurations.
* **The gap is the history features.** The other three gain 0.03 to 0.09 from them. By design the LSTM received only the raw signals.
* **Its window could not rebuild them (hypothesis).** The chosen window is 24 hours and nothing beyond 72 hours was tried, while several history features look back 4 to 8 days (3-day and 7-day changes and slopes, 24-hour mean against 7-day mean). Neither a longer window nor history inputs to the LSTM were tested.
* **Ruled out:** a longer window up to 72 hours (lift 0.290, 0.286, 0.278 at 24, 48, 72 hours); 32 units at 48 hours (worse); more training data (0.272 to 0.295 against 0.290).
* **Also weaker elsewhere:** lift varies 0.263-0.290 across seeds, raw probabilities are poor (Brier 0.206, 0.174 after calibration), and it loses the most under stress.

On the original one-chiller test data the LSTM looked best (AP 0.635), but with three events that figure moves between 0.393 and 0.651 when one is left out (section 2.3).

## 12. Regular, irregular and stress results, separately

14 days, alerts at the 0.5 budget with the thresholds described above. F1 threshold as defined above.

### 12.1 Regular spacing (30-70 days between faults): validation, pilot, replicates

Variant A:

{{regular_A}}

Variant B:

{{regular_B}}

### 12.2 Irregular and near-random spacing

Variant A:

{{irregular_A}}

Variant B:

{{irregular_B}}

### 12.3 Stress: changed operating conditions (noise x1.6-2.2, +3 to +6 C, weaker faults, double corruption)

Variant A:

{{stress_A}}

Variant B:

{{stress_B}}

### What the three conditions show

* **Regular spacing:** the sensor models hold their validation level on the pilot and replicates. The days-since-last-fault rule is ahead of all of them.
* **Irregular and near-random spacing:** that rule drops to lifts of 0.165 (memoryless) and 0.032 (irregular). The sensor models keep 0.32-0.44 in variant A (Random Forest 0.418 and 0.439). The hybrid, which leans on the calendar, drops to 0.180 and 0.037. AP is lower on the irregular set partly because it has fewer positive rows (20%), so compare lift.
* **Stress:** stress lift as a share of validation lift:

| Variant | Random Forest | XGBoost | Logistic regression | LSTM |
|---|---|---|---|---|
| A | 74% | 80% | 64% | 55% |
| B | 75% | 73% | 66% | 45% (fails the 50% condition) |

  Alerts suffer more than ranking: with frozen thresholds XGBoost detects 7% of faults and logistic regression 12% in variant A (B: 29% and 15%). The days-since-last-fault rule is unaffected because the stress set does not change fault spacing.

## 13. Unmet acceptance criteria and remaining limitations

### 13.1 Acceptance criteria (development)

The six conditions were fixed in `plan.md` section 9. Full table with intervals and fold wins: `acceptance_criteria.md`.

| Condition | Against sensor rules (benchmark 1) | Against days since last fault (benchmark 2, added later) |
|---|---|---|
| 1. AP lift at least 0.15 | met by all | met by all |
| 2. 90% interval of the AP advantage above zero | met by all | **failed** by LR, RF, XGBoost, LSTM; met by the hybrid |
| 3. At most 0.5 false alerts, more early warnings than the rule and at least 50% | **failed by every model, both variants** | **failed by every model, both variants** |
| 4. Wins 3 of 4 folds and the pilot | met by all | **failed** by LR, RF, XGBoost, LSTM |
| 5. Stress lift at least half of development lift | **failed** by LSTM variant B | **failed** by LSTM variant B |
| 6. Leakage tests and calibration | met by all | met by all |

**No model has a demonstrated meaningful advantage** under this report's reading, that every condition must hold on development *and* on the sealed test; on that reading the sealed tests cannot change the answer. The plan's wording is "on the dev OOF predictions for selection, and on the sealed final test for the verdict", which could also be read as deciding the verdict on the sealed test alone. Which is meant should be settled before the sealed sets are opened.

### 13.2 Limitations

1. Synthetic data from one simulator. Nothing here shows behaviour on real chillers.
2. All chillers come from one parameter distribution and none drifts, so "unseen chiller" and "later time" are easy and nearly equal.
3. Simulated fault spacing creates predictability no plant would have; this is why the calendar rule wins on regular fleets.
4. Feature set, settings and thresholds were chosen on the same folds reported as validation, so validation figures are slightly optimistic. Test fleets do not have this problem, except that fleets like the pilot were seen during development.
5. Development intervals rest on 24 chillers; each test fleet has only 4 to 8, and one fleet can differ from another by several points.
6. Row-level precision, recall and F1 depend on the threshold rule chosen here; the alert figures are the operational ones.
7. The LSTM was never given history features, and windows longer than 72 hours, a TCN and LightGBM were not run.
8. XGBoost and LSTM did not train on all 24 chillers.
9. Not computed: training metrics of the final models fitted on all 24 chillers (fold models are reported instead), and event-grouped cross-validation.
10. The sealed-set guard is enforced by code and logs, not by physical separation.
11. Alert thresholds chosen on development did not carry over to changed conditions (section 12.3). Calibrating a threshold for each new site was not tested.
12. Your reason for the 14-day horizon is still unwritten.

## Reproduce

The first attempt at these runs stopped when Windows Smart App Control blocked a TensorFlow file (`outputs/exp/logs/perf_A_blocked_attempt.log`, `perf_B_blocked_attempt.log`). A later plain retry loaded it; no security setting was changed. The sealed evaluation also needs TensorFlow, so loading it should be checked just before any approved run.

```
.venv/Scripts/python experiments/diagnostics/performance_report.py A    # about 1 hour
.venv/Scripts/python experiments/diagnostics/performance_report.py B
.venv/Scripts/python experiments/diagnostics/performance_report_tables.py
```

## Appendix: alerts at a budget of 1.0 false alerts per chiller-month, 14 days

Variant A:

{{events_A14_1}}

Variant B:

{{events_B14_1}}
