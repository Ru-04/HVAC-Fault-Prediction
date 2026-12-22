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

| Variant | Check | Comparisons | Largest difference |
|---|---|---|---|
| A | Refitted fold model reproduces the saved validation AP | 48 | 0.000000 AP |
| A | Rescored fleets reproduce the saved AP | 301 | 0.000000 AP |
| A | Rescored fleets reproduce the saved early warnings and false alerts | 602 | 0 events |
| B | Refitted fold model reproduces the saved validation AP | 48 | 0.000000 AP |
| B | Rescored fleets reproduce the saved AP | 301 | 0.000000 AP |
| B | Rescored fleets reproduce the saved early warnings and false alerts | 602 | 0 events |

## 1. Dataset sizes

Source: `outputs/exp/perf/sizes_A.csv`, `sizes_B.csv`; `data/fleet_v3/<set>/manifest.json`; `experiments/registry/final_seal*.json`. Rows are 15-minute observations.

### 1.1 Phase-2 sets

| Set | Role | Chillers | Rows (per variant) | Scored rows, 14 d (positive share) | Scored rows, 7 d | Scored rows, 3 d | Fault events | Events after the first 30 days |
|---|---|---|---|---|---|---|---|---|
| development | training and validation (folds) | 24 | 1,257,984 | 1,095,632 (29%) | 1,119,446 (14%) | 1,135,325 (6%) | 245 | 243 |
| pilot | independent test, regular | 6 | 210,240 | 172,887 (29%) | 179,515 (14%) | 183,472 (6%) | 39 | 39 |
| rep1 | independent test, regular | 8 | 419,328 | 363,761 (28%) | 372,683 (14%) | 378,724 (6%) | 76 | 75 |
| rep2 | independent test, regular | 8 | 419,328 | 364,309 (30%) | 372,943 (15%) | 378,632 (6%) | 82 | 82 |
| rep3 | independent test, regular | 8 | 419,328 | 364,613 (29%) | 373,256 (14%) | 379,015 (6%) | 81 | 80 |
| stress | changed operating conditions | 4 | 209,664 | 181,504 (30%) | 186,316 (15%) | 189,388 (6%) | 42 | 41 |
| memoryless | near-random spacing | 6 | 314,496 | 271,303 (30%) | 278,468 (15%) | 283,068 (6%) | 62 | 61 |
| irregular_dev | irregular spacing | 8 | 419,328 | 367,126 (20%) | 375,746 (10%) | 381,660 (4%) | 58 | 57 |
| final primary (sealed) | not evaluated | 8 | 417,728 | not read | not read | not read | 81 | not read |
| final secondary (sealed) | not evaluated | 8 | 417,728 | not read | not read | not read | 64 | not read |

Variants A and B have identical counts (only the meaning of the load column differs).

For the sealed sets only the counts recorded at sealing are shown; scored rows and positive shares would require reading them.

### 1.2 Development folds

Fold k trains on 18 chillers before the cut (with a 14-day purge) and validates on the other 6 after it. Trees and logistic regression are fitted on every 4th row. XGBoost and the LSTM keep 3 of the 18 for early stopping, and the LSTM uses half of the remaining sequences.

| Fold | Cut date | Held-out chillers | Training chillers | Hourly fitting rows, 18 / 15 chillers | Training-metric rows (15 chillers) | of which scored (positive) | Training events | Validation rows | of which scored (positive) | Validation events |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-06-01 | DEV04 DEV05 DEV13 DEV15 DEV16 DEV19 | 18 | 42,235 / 34,760 | 154,080 | 139,040 (30%) | 32 | 227,520 | 209,976 (28%) | 45 |
| 2 | 2026-09-01 | DEV01 DEV08 DEV09 DEV11 DEV18 DEV20 | 18 | 79,245 / 65,840 | 286,560 | 263,358 (29%) | 59 | 174,528 | 159,245 (29%) | 35 |
| 3 | 2026-12-01 | DEV02 DEV06 DEV07 DEV14 DEV17 DEV23 | 18 | 116,419 / 97,115 | 417,600 | 388,458 (29%) | 86 | 122,112 | 108,357 (30%) | 24 |
| 4 | 2027-03-01 | DEV03 DEV10 DEV12 DEV21 DEV22 DEV24 | 18 | 154,157 / 128,045 | 547,200 | 512,176 (30%) | 115 | 70,272 | 59,095 (31%) | 15 |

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

| Model | Fold 1 AP | Fold 2 | Fold 3 | Fold 4 | Mean | Range |
|---|---|---|---|---|---|---|
| Random Forest | 0.601 | 0.683 | 0.702 | 0.682 | 0.667 | 0.101 |
| XGBoost | 0.556 | 0.644 | 0.701 | 0.696 | 0.649 | 0.144 |
| Logistic regression | 0.546 | 0.636 | 0.654 | 0.608 | 0.611 | 0.108 |
| LSTM | 0.533 | 0.574 | 0.610 | 0.632 | 0.587 | 0.099 |
| RF + calendar (diagnostic) | 0.817 | 0.824 | 0.842 | 0.852 | 0.834 | 0.035 |
| Rule: days since last fault | 0.784 | 0.740 | 0.818 | 0.758 | 0.775 | 0.078 |
| Rule: vibration | 0.407 | 0.488 | 0.482 | 0.522 | 0.475 | 0.115 |

Variant B:

| Model | Fold 1 AP | Fold 2 | Fold 3 | Fold 4 | Mean | Range |
|---|---|---|---|---|---|---|
| Random Forest | 0.595 | 0.684 | 0.704 | 0.676 | 0.665 | 0.109 |
| XGBoost | 0.544 | 0.664 | 0.697 | 0.648 | 0.638 | 0.153 |
| Logistic regression | 0.557 | 0.638 | 0.654 | 0.605 | 0.613 | 0.097 |
| LSTM | 0.548 | 0.610 | 0.622 | 0.630 | 0.602 | 0.083 |
| RF + calendar (diagnostic) | 0.817 | 0.822 | 0.843 | 0.848 | 0.833 | 0.031 |
| Rule: days since last fault | 0.784 | 0.740 | 0.818 | 0.758 | 0.775 | 0.078 |
| Rule: vibration | 0.407 | 0.488 | 0.482 | 0.522 | 0.475 | 0.115 |

### 2.2 Unseen chillers against later time

One model per fold, scored three ways. Source: `outputs/exp/metrics/generalisation_A.csv`, `generalisation_B.csv`. Unseen chillers under changed operating conditions are the stress set (section 12).

Variant A:

| Model (AP / lift / ROC-AUC) | Known chillers, later time | Unseen chillers, same period | Unseen chillers, later time |
|---|---|---|---|
| Random Forest | 0.645 / 0.357 / 0.802 | 0.646 / 0.350 / 0.804 | 0.667 / 0.371 / 0.808 |
| XGBoost | 0.629 / 0.342 / 0.800 | 0.641 / 0.346 / 0.815 | 0.649 / 0.353 / 0.808 |
| Logistic regression | 0.595 / 0.307 / 0.784 | 0.602 / 0.307 / 0.803 | 0.611 / 0.315 / 0.787 |
| LSTM | 0.568 / 0.280 / 0.734 | 0.579 / 0.284 / 0.768 | 0.587 / 0.290 / 0.744 |
| Rule: days since last fault | 0.797 / 0.509 / 0.901 | 0.796 / 0.501 / 0.899 | 0.775 / 0.479 / 0.885 |
| Rule: vibration | 0.460 / 0.173 / 0.642 | 0.453 / 0.158 / 0.651 | 0.475 / 0.178 / 0.634 |

Variant B:

| Model (AP / lift / ROC-AUC) | Known chillers, later time | Unseen chillers, same period | Unseen chillers, later time |
|---|---|---|---|
| Random Forest | 0.643 / 0.355 / 0.799 | 0.647 / 0.352 / 0.803 | 0.665 / 0.369 / 0.804 |
| XGBoost | 0.622 / 0.334 / 0.795 | 0.646 / 0.351 / 0.819 | 0.638 / 0.342 / 0.801 |
| Logistic regression | 0.597 / 0.310 / 0.782 | 0.606 / 0.311 / 0.800 | 0.613 / 0.317 / 0.785 |
| LSTM | 0.582 / 0.293 / 0.740 | 0.578 / 0.284 / 0.761 | 0.602 / 0.305 / 0.753 |
| Rule: days since last fault | 0.797 / 0.509 / 0.901 | 0.796 / 0.501 / 0.899 | 0.775 / 0.479 / 0.885 |
| Rule: vibration | 0.460 / 0.173 / 0.642 | 0.453 / 0.158 / 0.651 | 0.475 / 0.178 / 0.634 |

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

| Model (mean 14-day lift over 4 folds) | Seed 42 | Seed 43 | Seed 44 | Mean | Standard deviation | Range |
|---|---|---|---|---|---|---|
| Random Forest | 0.371 | 0.374 | 0.373 | 0.373 | 0.002 | 0.003 |
| XGBoost | 0.353 | 0.339 | 0.355 | 0.349 | 0.009 | 0.016 |
| LSTM | 0.290 | 0.263 | 0.263 | 0.272 | 0.016 | 0.027 |

Variant B:

| Model (mean 14-day lift over 4 folds) | Seed 42 | Seed 43 | Seed 44 | Mean | Standard deviation | Range |
|---|---|---|---|---|---|---|
| Random Forest | 0.369 | 0.368 | 0.367 | 0.368 | 0.001 | 0.001 |
| XGBoost | 0.342 | 0.337 | 0.306 | 0.328 | 0.020 | 0.036 |
| LSTM | 0.305 | 0.281 | 0.276 | 0.288 | 0.015 | 0.029 |

### 2.5 Independent seeds: three replicate fleets

Three fleets of 8 chillers from master seeds 8001-8003, frozen models, 14 days. Source: `outputs/exp/perf/rows_*.csv`, `events_*.csv`.

Variant A:

| Model (replicate 1 / 2 / 3) | AP | Lift | Mean lift (sd) | Warned >= 7 d early | False alerts / chiller-month |
|---|---|---|---|---|---|
| Random Forest | 0.652 / 0.674 / 0.650 | 0.376 / 0.378 / 0.358 | 0.371 (0.011) | 31% / 29% / 26% | 0.26 / 0.26 / 0.28 |
| XGBoost | 0.654 / 0.660 / 0.632 | 0.378 / 0.364 / 0.340 | 0.361 (0.019) | 25% / 32% / 22% | 0.23 / 0.24 / 0.23 |
| Logistic regression | 0.602 / 0.588 / 0.560 | 0.327 / 0.291 / 0.268 | 0.295 (0.029) | 19% / 23% / 21% | 0.22 / 0.36 / 0.40 |
| LSTM | 0.545 / 0.578 / 0.519 | 0.271 / 0.280 / 0.226 | 0.259 (0.029) | 19% / 22% / 26% | 0.29 / 0.44 / 0.45 |
| RF + calendar (diagnostic) | 0.859 / 0.835 / 0.868 | 0.583 / 0.539 / 0.576 | 0.566 (0.024) | 40% / 39% / 42% | 0.51 / 0.43 / 0.42 |
| Rule: days since last fault | 0.786 / 0.745 / 0.778 | 0.511 / 0.449 / 0.486 | 0.482 (0.031) | 43% / 40% / 29% | 0.35 / 0.28 / 0.32 |
| Rule: vibration | 0.462 / 0.471 / 0.454 | 0.186 / 0.175 / 0.162 | 0.174 (0.012) | 16% / 18% / 24% | 0.18 / 0.30 / 0.33 |

Variant B:

| Model (replicate 1 / 2 / 3) | AP | Lift | Mean lift (sd) | Warned >= 7 d early | False alerts / chiller-month |
|---|---|---|---|---|---|
| Random Forest | 0.644 / 0.672 / 0.645 | 0.368 / 0.376 / 0.353 | 0.366 (0.012) | 39% / 38% / 34% | 0.34 / 0.43 / 0.38 |
| XGBoost | 0.631 / 0.651 / 0.616 | 0.356 / 0.355 / 0.323 | 0.344 (0.018) | 31% / 37% / 22% | 0.35 / 0.50 / 0.47 |
| Logistic regression | 0.599 / 0.593 / 0.557 | 0.324 / 0.297 / 0.265 | 0.295 (0.029) | 27% / 28% / 21% | 0.24 / 0.38 / 0.50 |
| LSTM | 0.516 / 0.580 / 0.494 | 0.242 / 0.282 / 0.202 | 0.242 (0.040) | 27% / 27% / 29% | 0.29 / 0.40 / 0.59 |
| RF + calendar (diagnostic) | 0.856 / 0.834 / 0.865 | 0.580 / 0.538 / 0.573 | 0.564 (0.022) | 45% / 40% / 42% | 0.45 / 0.43 / 0.41 |
| Rule: days since last fault | 0.786 / 0.745 / 0.778 | 0.511 / 0.449 / 0.486 | 0.482 (0.031) | 43% / 40% / 29% | 0.35 / 0.28 / 0.32 |
| Rule: vibration | 0.462 / 0.471 / 0.454 | 0.186 / 0.175 / 0.162 | 0.174 (0.012) | 16% / 18% / 24% | 0.18 / 0.30 / 0.33 |

## 3-6. Training, validation and development-test metrics, 14-day horizon, both load variants

Variant B expresses load as a share of rated capacity instead of available capacity.

### Row level, variant A

| Model | Data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Brier | Brier of constant |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 0.887 | 0.297 | 0.946 | 0.729 | 0.871 | 0.793 | 0.095 | 0.209 |
| Random Forest | Validation | 0.667 | 0.296 | 0.808 | 0.574 | 0.685 | 0.624 | 0.153 | 0.209 |
| Random Forest | Pilot | 0.701 | 0.292 | 0.819 | 0.558 | 0.679 | 0.612 | 0.146 | 0.207 |
| Random Forest | Replicates 1-3 (mean) | 0.659 | 0.288 | 0.815 | 0.601 | 0.633 | 0.616 | 0.150 | 0.205 |
| Random Forest | Stress | 0.575 | 0.302 | 0.763 | 0.559 | 0.546 | 0.552 | 0.176 | 0.211 |
| Random Forest | Memoryless | 0.717 | 0.299 | 0.833 | 0.597 | 0.708 | 0.648 | 0.142 | 0.210 |
| Random Forest | Irregular | 0.639 | 0.200 | 0.838 | 0.496 | 0.701 | 0.581 | 0.115 | 0.168 |
| XGBoost | Training | 0.790 | 0.297 | 0.901 | 0.658 | 0.809 | 0.723 | 0.123 | 0.209 |
| XGBoost | Validation | 0.649 | 0.296 | 0.808 | 0.546 | 0.689 | 0.602 | 0.158 | 0.209 |
| XGBoost | Pilot | 0.669 | 0.292 | 0.817 | 0.523 | 0.742 | 0.614 | 0.150 | 0.207 |
| XGBoost | Replicates 1-3 (mean) | 0.649 | 0.288 | 0.820 | 0.571 | 0.680 | 0.620 | 0.152 | 0.205 |
| XGBoost | Stress | 0.587 | 0.302 | 0.760 | 0.723 | 0.232 | 0.351 | 0.204 | 0.211 |
| XGBoost | Memoryless | 0.694 | 0.299 | 0.831 | 0.559 | 0.744 | 0.639 | 0.147 | 0.210 |
| XGBoost | Irregular | 0.609 | 0.200 | 0.838 | 0.451 | 0.739 | 0.560 | 0.120 | 0.168 |
| Logistic regression | Training | 0.635 | 0.297 | 0.820 | 0.550 | 0.747 | 0.633 | 0.155 | 0.209 |
| Logistic regression | Validation | 0.611 | 0.296 | 0.787 | 0.507 | 0.704 | 0.587 | 0.163 | 0.209 |
| Logistic regression | Pilot | 0.611 | 0.292 | 0.795 | 0.567 | 0.662 | 0.611 | 0.160 | 0.207 |
| Logistic regression | Replicates 1-3 (mean) | 0.583 | 0.288 | 0.790 | 0.556 | 0.625 | 0.588 | 0.164 | 0.205 |
| Logistic regression | Stress | 0.504 | 0.302 | 0.744 | 0.586 | 0.184 | 0.280 | 0.220 | 0.211 |
| Logistic regression | Memoryless | 0.632 | 0.299 | 0.809 | 0.565 | 0.686 | 0.620 | 0.158 | 0.210 |
| Logistic regression | Irregular | 0.531 | 0.200 | 0.811 | 0.427 | 0.703 | 0.531 | 0.127 | 0.168 |
| LSTM | Training | 0.645 | 0.296 | 0.810 | 0.551 | 0.719 | 0.623 | 0.157 | 0.209 |
| LSTM | Validation | 0.587 | 0.297 | 0.744 | 0.485 | 0.649 | 0.553 | 0.174 | 0.209 |
| LSTM | Pilot | 0.596 | 0.293 | 0.737 | 0.491 | 0.653 | 0.561 | 0.171 | 0.207 |
| LSTM | Replicates 1-3 (mean) | 0.547 | 0.288 | 0.730 | 0.542 | 0.501 | 0.517 | 0.176 | 0.205 |
| LSTM | Stress | 0.458 | 0.300 | 0.680 | 0.483 | 0.401 | 0.438 | 0.197 | 0.210 |
| LSTM | Memoryless | 0.622 | 0.301 | 0.755 | 0.552 | 0.648 | 0.596 | 0.168 | 0.210 |
| LSTM | Irregular | 0.517 | 0.201 | 0.766 | 0.438 | 0.636 | 0.519 | 0.134 | 0.169 |
| RF + calendar (diagnostic) | Training | 0.930 | 0.297 | 0.968 | 0.811 | 0.885 | 0.845 | 0.071 | 0.209 |
| RF + calendar (diagnostic) | Validation | 0.834 | 0.296 | 0.912 | 0.711 | 0.752 | 0.726 | 0.109 | 0.209 |
| RF + calendar (diagnostic) | Pilot | 0.829 | 0.292 | 0.931 | 0.759 | 0.769 | 0.764 | 0.099 | 0.207 |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 0.854 | 0.288 | 0.926 | 0.736 | 0.769 | 0.752 | 0.098 | 0.205 |
| RF + calendar (diagnostic) | Stress | 0.830 | 0.302 | 0.906 | 0.751 | 0.683 | 0.715 | 0.113 | 0.211 |
| RF + calendar (diagnostic) | Memoryless | 0.479 | 0.299 | 0.748 | 0.529 | 0.657 | 0.586 | 0.223 | 0.210 |
| RF + calendar (diagnostic) | Irregular | 0.237 | 0.200 | 0.634 | 0.290 | 0.762 | 0.421 | 0.358 | 0.168 |
| Rule: days since last fault | Training | 0.779 | 0.297 | 0.887 | 0.599 | 0.797 | 0.677 | - | - |
| Rule: days since last fault | Validation | 0.775 | 0.296 | 0.885 | 0.594 | 0.755 | 0.653 | - | - |
| Rule: days since last fault | Pilot | 0.750 | 0.292 | 0.898 | 0.628 | 0.860 | 0.726 | - | - |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.770 | 0.288 | 0.884 | 0.573 | 0.831 | 0.678 | - | - |
| Rule: days since last fault | Stress | 0.783 | 0.302 | 0.883 | 0.581 | 0.803 | 0.675 | - | - |
| Rule: days since last fault | Memoryless | 0.464 | 0.299 | 0.685 | 0.404 | 0.590 | 0.479 | - | - |
| Rule: days since last fault | Irregular | 0.232 | 0.200 | 0.576 | 0.251 | 0.734 | 0.374 | - | - |
| Rule: vibration | Training | 0.421 | 0.297 | 0.610 | 0.314 | 0.894 | 0.463 | - | - |
| Rule: vibration | Validation | 0.475 | 0.296 | 0.634 | 0.307 | 0.830 | 0.439 | - | - |
| Rule: vibration | Pilot | 0.526 | 0.293 | 0.672 | 0.294 | 0.979 | 0.452 | - | - |
| Rule: vibration | Replicates 1-3 (mean) | 0.462 | 0.288 | 0.645 | 0.305 | 0.960 | 0.463 | - | - |
| Rule: vibration | Stress | 0.414 | 0.302 | 0.629 | 0.312 | 0.984 | 0.473 | - | - |
| Rule: vibration | Memoryless | 0.477 | 0.299 | 0.630 | 0.302 | 0.957 | 0.460 | - | - |
| Rule: vibration | Irregular | 0.382 | 0.199 | 0.647 | 0.203 | 0.960 | 0.335 | - | - |
| Rule: vibration_z | Training | 0.406 | 0.297 | 0.620 | 0.354 | 0.694 | 0.464 | - | - |
| Rule: vibration_z | Validation | 0.445 | 0.296 | 0.628 | 0.386 | 0.639 | 0.464 | - | - |
| Rule: vibration_z | Pilot | 0.491 | 0.293 | 0.672 | 0.430 | 0.569 | 0.490 | - | - |
| Rule: vibration_z | Replicates 1-3 (mean) | 0.455 | 0.288 | 0.644 | 0.381 | 0.594 | 0.463 | - | - |
| Rule: vibration_z | Stress | 0.420 | 0.302 | 0.634 | 0.396 | 0.570 | 0.468 | - | - |
| Rule: vibration_z | Memoryless | 0.467 | 0.299 | 0.636 | 0.403 | 0.503 | 0.447 | - | - |
| Rule: vibration_z | Irregular | 0.369 | 0.199 | 0.635 | 0.238 | 0.742 | 0.360 | - | - |

### Alerts at the 0.5 budget, variant A

| Model | Data | Fault events | Detected | Warned >= 7 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 96% | 55% | 55% | 0.27 | 73% | 484 |
| Random Forest | Validation | 119 | 81% | 42% | 42% | 0.47 | 56% | 223 |
| Random Forest | Pilot | 39 | 82% | 38% | 38% | 0.34 | 66% | 62 |
| Random Forest | Replicates 1-3 (mean) | 237 | 72% | 29% | 29% | 0.26 | 68% | 342 |
| Random Forest | Stress | 41 | 46% | 15% | 15% | 0.19 | 65% | 42 |
| Random Forest | Memoryless | 61 | 79% | 38% | 38% | 0.37 | 60% | 91 |
| Random Forest | Irregular | 57 | 82% | 28% | 28% | 0.32 | 57% | 99 |
| XGBoost | Training | 292 | 87% | 43% | 43% | 0.34 | 66% | 500 |
| XGBoost | Validation | 119 | 67% | 29% | 29% | 0.46 | 53% | 200 |
| XGBoost | Pilot | 39 | 77% | 31% | 31% | 0.30 | 64% | 57 |
| XGBoost | Replicates 1-3 (mean) | 237 | 65% | 27% | 27% | 0.24 | 68% | 302 |
| XGBoost | Stress | 41 | 7% | 2% | 2% | 0.00 | 100% | 6 |
| XGBoost | Memoryless | 61 | 79% | 39% | 39% | 0.39 | 60% | 97 |
| XGBoost | Irregular | 57 | 74% | 30% | 30% | 0.28 | 59% | 94 |
| Logistic regression | Training | 292 | 84% | 30% | 30% | 0.50 | 56% | 567 |
| Logistic regression | Validation | 119 | 80% | 34% | 34% | 0.48 | 54% | 210 |
| Logistic regression | Pilot | 39 | 85% | 31% | 31% | 0.32 | 68% | 65 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 68% | 21% | 21% | 0.33 | 60% | 354 |
| Logistic regression | Stress | 41 | 12% | 0% | 0% | 0.10 | 45% | 14 |
| Logistic regression | Memoryless | 61 | 82% | 28% | 28% | 0.41 | 58% | 106 |
| Logistic regression | Irregular | 57 | 84% | 26% | 26% | 0.45 | 47% | 119 |
| LSTM | Training | 292 | 79% | 32% | 32% | 0.47 | 56% | 527 |
| LSTM | Validation | 119 | 61% | 24% | 24% | 0.45 | 49% | 185 |
| LSTM | Pilot | 39 | 87% | 31% | 31% | 0.52 | 54% | 70 |
| LSTM | Replicates 1-3 (mean) | 237 | 65% | 22% | 22% | 0.39 | 52% | 336 |
| LSTM | Stress | 41 | 54% | 10% | 10% | 0.43 | 46% | 56 |
| LSTM | Memoryless | 61 | 75% | 33% | 33% | 0.43 | 55% | 96 |
| LSTM | Irregular | 57 | 77% | 32% | 32% | 0.45 | 45% | 112 |
| RF + calendar (diagnostic) | Training | 292 | 98% | 53% | 53% | 0.35 | 66% | 494 |
| RF + calendar (diagnostic) | Validation | 119 | 95% | 45% | 45% | 0.51 | 57% | 229 |
| RF + calendar (diagnostic) | Pilot | 39 | 95% | 59% | 59% | 0.37 | 66% | 69 |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 237 | 95% | 41% | 41% | 0.45 | 60% | 433 |
| RF + calendar (diagnostic) | Stress | 41 | 85% | 39% | 39% | 0.37 | 65% | 68 |
| RF + calendar (diagnostic) | Memoryless | 61 | 92% | 48% | 48% | 0.61 | 50% | 119 |
| RF + calendar (diagnostic) | Irregular | 57 | 93% | 37% | 37% | 1.11 | 29% | 201 |
| Rule: days since last fault | Training | 292 | 79% | 36% | 36% | 0.35 | 59% | 403 |
| Rule: days since last fault | Validation | 119 | 79% | 33% | 33% | 0.38 | 58% | 173 |
| Rule: days since last fault | Pilot | 39 | 82% | 33% | 33% | 0.25 | 68% | 52 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 78% | 37% | 37% | 0.32 | 61% | 315 |
| Rule: days since last fault | Stress | 41 | 73% | 46% | 46% | 0.29 | 62% | 49 |
| Rule: days since last fault | Memoryless | 61 | 54% | 20% | 20% | 0.54 | 40% | 86 |
| Rule: days since last fault | Irregular | 57 | 61% | 28% | 28% | 0.93 | 23% | 157 |
| Rule: vibration | Training | 292 | 55% | 19% | 19% | 0.57 | 41% | 463 |
| Rule: vibration | Validation | 119 | 52% | 15% | 15% | 0.50 | 42% | 165 |
| Rule: vibration | Pilot | 39 | 46% | 31% | 31% | 0.37 | 51% | 55 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 44% | 19% | 19% | 0.27 | 55% | 239 |
| Rule: vibration | Stress | 41 | 51% | 29% | 29% | 0.50 | 45% | 60 |
| Rule: vibration | Memoryless | 61 | 39% | 18% | 18% | 0.36 | 44% | 65 |
| Rule: vibration | Irregular | 57 | 44% | 16% | 16% | 0.33 | 39% | 72 |
| Rule: vibration_z | Training | 292 | 46% | 21% | 21% | 0.48 | 42% | 402 |
| Rule: vibration_z | Validation | 119 | 50% | 24% | 24% | 0.53 | 40% | 176 |
| Rule: vibration_z | Pilot | 39 | 51% | 23% | 23% | 0.44 | 43% | 52 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 50% | 19% | 19% | 0.45 | 43% | 312 |
| Rule: vibration_z | Stress | 41 | 46% | 24% | 24% | 0.43 | 44% | 52 |
| Rule: vibration_z | Memoryless | 61 | 46% | 18% | 18% | 0.39 | 44% | 67 |
| Rule: vibration_z | Irregular | 57 | 56% | 26% | 26% | 0.70 | 27% | 123 |

### Row level, variant B

| Model | Data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Brier | Brier of constant |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 0.883 | 0.297 | 0.942 | 0.723 | 0.859 | 0.785 | 0.097 | 0.209 |
| Random Forest | Validation | 0.665 | 0.296 | 0.804 | 0.564 | 0.677 | 0.613 | 0.154 | 0.209 |
| Random Forest | Pilot | 0.695 | 0.292 | 0.814 | 0.565 | 0.669 | 0.613 | 0.148 | 0.207 |
| Random Forest | Replicates 1-3 (mean) | 0.654 | 0.288 | 0.811 | 0.599 | 0.620 | 0.609 | 0.151 | 0.205 |
| Random Forest | Stress | 0.577 | 0.302 | 0.762 | 0.564 | 0.542 | 0.553 | 0.175 | 0.211 |
| Random Forest | Memoryless | 0.712 | 0.299 | 0.830 | 0.602 | 0.693 | 0.644 | 0.144 | 0.210 |
| Random Forest | Irregular | 0.635 | 0.200 | 0.835 | 0.501 | 0.692 | 0.581 | 0.116 | 0.168 |
| XGBoost | Training | 0.783 | 0.297 | 0.895 | 0.632 | 0.831 | 0.717 | 0.124 | 0.209 |
| XGBoost | Validation | 0.638 | 0.296 | 0.801 | 0.544 | 0.689 | 0.600 | 0.159 | 0.209 |
| XGBoost | Pilot | 0.674 | 0.292 | 0.812 | 0.505 | 0.750 | 0.603 | 0.152 | 0.207 |
| XGBoost | Replicates 1-3 (mean) | 0.633 | 0.288 | 0.808 | 0.542 | 0.701 | 0.611 | 0.155 | 0.205 |
| XGBoost | Stress | 0.552 | 0.302 | 0.748 | 0.565 | 0.383 | 0.456 | 0.189 | 0.211 |
| XGBoost | Memoryless | 0.693 | 0.299 | 0.824 | 0.539 | 0.754 | 0.628 | 0.149 | 0.210 |
| XGBoost | Irregular | 0.603 | 0.200 | 0.834 | 0.437 | 0.760 | 0.555 | 0.123 | 0.168 |
| Logistic regression | Training | 0.636 | 0.297 | 0.819 | 0.556 | 0.740 | 0.634 | 0.155 | 0.209 |
| Logistic regression | Validation | 0.613 | 0.296 | 0.785 | 0.513 | 0.697 | 0.589 | 0.163 | 0.209 |
| Logistic regression | Pilot | 0.612 | 0.292 | 0.794 | 0.565 | 0.657 | 0.607 | 0.160 | 0.207 |
| Logistic regression | Replicates 1-3 (mean) | 0.583 | 0.288 | 0.789 | 0.557 | 0.612 | 0.583 | 0.164 | 0.205 |
| Logistic regression | Stress | 0.510 | 0.302 | 0.744 | 0.595 | 0.185 | 0.282 | 0.217 | 0.211 |
| Logistic regression | Memoryless | 0.629 | 0.299 | 0.805 | 0.569 | 0.671 | 0.616 | 0.159 | 0.210 |
| Logistic regression | Irregular | 0.539 | 0.200 | 0.811 | 0.434 | 0.700 | 0.536 | 0.127 | 0.168 |
| LSTM | Training | 0.654 | 0.296 | 0.814 | 0.537 | 0.752 | 0.623 | 0.156 | 0.209 |
| LSTM | Validation | 0.602 | 0.297 | 0.753 | 0.500 | 0.665 | 0.546 | 0.175 | 0.209 |
| LSTM | Pilot | 0.587 | 0.293 | 0.724 | 0.449 | 0.696 | 0.546 | 0.177 | 0.207 |
| LSTM | Replicates 1-3 (mean) | 0.530 | 0.288 | 0.704 | 0.520 | 0.519 | 0.517 | 0.179 | 0.205 |
| LSTM | Stress | 0.437 | 0.300 | 0.629 | 0.455 | 0.363 | 0.404 | 0.209 | 0.210 |
| LSTM | Memoryless | 0.627 | 0.301 | 0.746 | 0.523 | 0.636 | 0.574 | 0.169 | 0.210 |
| LSTM | Irregular | 0.474 | 0.201 | 0.716 | 0.374 | 0.567 | 0.451 | 0.145 | 0.169 |
| RF + calendar (diagnostic) | Training | 0.929 | 0.297 | 0.967 | 0.809 | 0.880 | 0.841 | 0.072 | 0.209 |
| RF + calendar (diagnostic) | Validation | 0.833 | 0.296 | 0.911 | 0.708 | 0.751 | 0.723 | 0.110 | 0.209 |
| RF + calendar (diagnostic) | Pilot | 0.829 | 0.292 | 0.931 | 0.766 | 0.754 | 0.760 | 0.099 | 0.207 |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 0.852 | 0.288 | 0.925 | 0.744 | 0.756 | 0.750 | 0.099 | 0.205 |
| RF + calendar (diagnostic) | Stress | 0.829 | 0.302 | 0.905 | 0.757 | 0.666 | 0.709 | 0.113 | 0.211 |
| RF + calendar (diagnostic) | Memoryless | 0.477 | 0.299 | 0.747 | 0.530 | 0.643 | 0.581 | 0.224 | 0.210 |
| RF + calendar (diagnostic) | Irregular | 0.237 | 0.200 | 0.634 | 0.292 | 0.753 | 0.421 | 0.358 | 0.168 |
| Rule: days since last fault | Training | 0.779 | 0.297 | 0.887 | 0.599 | 0.797 | 0.677 | - | - |
| Rule: days since last fault | Validation | 0.775 | 0.296 | 0.885 | 0.594 | 0.755 | 0.653 | - | - |
| Rule: days since last fault | Pilot | 0.750 | 0.292 | 0.898 | 0.628 | 0.860 | 0.726 | - | - |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.770 | 0.288 | 0.884 | 0.573 | 0.831 | 0.678 | - | - |
| Rule: days since last fault | Stress | 0.783 | 0.302 | 0.883 | 0.581 | 0.803 | 0.675 | - | - |
| Rule: days since last fault | Memoryless | 0.464 | 0.299 | 0.685 | 0.404 | 0.590 | 0.479 | - | - |
| Rule: days since last fault | Irregular | 0.232 | 0.200 | 0.576 | 0.251 | 0.734 | 0.374 | - | - |
| Rule: vibration | Training | 0.421 | 0.297 | 0.610 | 0.314 | 0.894 | 0.463 | - | - |
| Rule: vibration | Validation | 0.475 | 0.296 | 0.634 | 0.307 | 0.830 | 0.439 | - | - |
| Rule: vibration | Pilot | 0.526 | 0.293 | 0.672 | 0.294 | 0.979 | 0.452 | - | - |
| Rule: vibration | Replicates 1-3 (mean) | 0.462 | 0.288 | 0.645 | 0.305 | 0.960 | 0.463 | - | - |
| Rule: vibration | Stress | 0.414 | 0.302 | 0.629 | 0.312 | 0.984 | 0.473 | - | - |
| Rule: vibration | Memoryless | 0.477 | 0.299 | 0.630 | 0.302 | 0.957 | 0.460 | - | - |
| Rule: vibration | Irregular | 0.382 | 0.199 | 0.647 | 0.203 | 0.960 | 0.335 | - | - |
| Rule: vibration_z | Training | 0.406 | 0.297 | 0.620 | 0.354 | 0.694 | 0.464 | - | - |
| Rule: vibration_z | Validation | 0.445 | 0.296 | 0.628 | 0.386 | 0.639 | 0.464 | - | - |
| Rule: vibration_z | Pilot | 0.491 | 0.293 | 0.672 | 0.430 | 0.569 | 0.490 | - | - |
| Rule: vibration_z | Replicates 1-3 (mean) | 0.455 | 0.288 | 0.644 | 0.381 | 0.594 | 0.463 | - | - |
| Rule: vibration_z | Stress | 0.420 | 0.302 | 0.634 | 0.396 | 0.570 | 0.468 | - | - |
| Rule: vibration_z | Memoryless | 0.467 | 0.299 | 0.636 | 0.403 | 0.503 | 0.447 | - | - |
| Rule: vibration_z | Irregular | 0.369 | 0.199 | 0.635 | 0.238 | 0.742 | 0.360 | - | - |

### Alerts at the 0.5 budget, variant B

| Model | Data | Fault events | Detected | Warned >= 7 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 96% | 56% | 56% | 0.29 | 72% | 530 |
| Random Forest | Validation | 119 | 72% | 30% | 30% | 0.43 | 57% | 207 |
| Random Forest | Pilot | 39 | 90% | 46% | 46% | 0.49 | 57% | 72 |
| Random Forest | Replicates 1-3 (mean) | 237 | 79% | 37% | 37% | 0.38 | 62% | 413 |
| Random Forest | Stress | 41 | 61% | 22% | 22% | 0.32 | 60% | 54 |
| Random Forest | Memoryless | 61 | 85% | 48% | 48% | 0.46 | 58% | 112 |
| Random Forest | Irregular | 57 | 88% | 37% | 37% | 0.37 | 57% | 112 |
| XGBoost | Training | 292 | 93% | 45% | 45% | 0.54 | 56% | 607 |
| XGBoost | Validation | 119 | 65% | 26% | 26% | 0.46 | 51% | 197 |
| XGBoost | Pilot | 39 | 90% | 44% | 44% | 0.57 | 52% | 77 |
| XGBoost | Replicates 1-3 (mean) | 237 | 79% | 30% | 30% | 0.44 | 55% | 402 |
| XGBoost | Stress | 41 | 29% | 10% | 10% | 0.16 | 62% | 33 |
| XGBoost | Memoryless | 61 | 87% | 46% | 46% | 0.57 | 50% | 117 |
| XGBoost | Irregular | 57 | 89% | 28% | 28% | 0.49 | 46% | 122 |
| Logistic regression | Training | 292 | 84% | 31% | 31% | 0.51 | 58% | 598 |
| Logistic regression | Validation | 119 | 78% | 39% | 39% | 0.52 | 53% | 229 |
| Logistic regression | Pilot | 39 | 90% | 31% | 31% | 0.34 | 67% | 68 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 73% | 25% | 25% | 0.37 | 58% | 372 |
| Logistic regression | Stress | 41 | 15% | 0% | 0% | 0.08 | 55% | 16 |
| Logistic regression | Memoryless | 61 | 84% | 34% | 34% | 0.43 | 58% | 108 |
| Logistic regression | Irregular | 57 | 88% | 28% | 28% | 0.49 | 47% | 127 |
| LSTM | Training | 292 | 83% | 32% | 32% | 0.52 | 54% | 558 |
| LSTM | Validation | 119 | 66% | 27% | 27% | 0.52 | 51% | 217 |
| LSTM | Pilot | 39 | 92% | 36% | 36% | 0.79 | 47% | 94 |
| LSTM | Replicates 1-3 (mean) | 237 | 68% | 27% | 27% | 0.43 | 54% | 386 |
| LSTM | Stress | 41 | 49% | 20% | 20% | 0.43 | 46% | 57 |
| LSTM | Memoryless | 61 | 85% | 36% | 36% | 0.61 | 50% | 126 |
| LSTM | Irregular | 57 | 77% | 25% | 25% | 0.68 | 37% | 144 |
| RF + calendar (diagnostic) | Training | 292 | 98% | 51% | 51% | 0.38 | 64% | 490 |
| RF + calendar (diagnostic) | Validation | 119 | 95% | 45% | 45% | 0.51 | 55% | 221 |
| RF + calendar (diagnostic) | Pilot | 39 | 95% | 49% | 49% | 0.41 | 62% | 68 |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 237 | 96% | 43% | 43% | 0.43 | 60% | 411 |
| RF + calendar (diagnostic) | Stress | 41 | 88% | 29% | 29% | 0.37 | 62% | 62 |
| RF + calendar (diagnostic) | Memoryless | 61 | 89% | 43% | 43% | 0.57 | 50% | 110 |
| RF + calendar (diagnostic) | Irregular | 57 | 95% | 40% | 40% | 1.07 | 30% | 198 |
| Rule: days since last fault | Training | 292 | 79% | 36% | 36% | 0.35 | 59% | 403 |
| Rule: days since last fault | Validation | 119 | 79% | 33% | 33% | 0.38 | 58% | 173 |
| Rule: days since last fault | Pilot | 39 | 82% | 33% | 33% | 0.25 | 68% | 52 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 78% | 37% | 37% | 0.32 | 61% | 315 |
| Rule: days since last fault | Stress | 41 | 73% | 46% | 46% | 0.29 | 62% | 49 |
| Rule: days since last fault | Memoryless | 61 | 54% | 20% | 20% | 0.54 | 40% | 86 |
| Rule: days since last fault | Irregular | 57 | 61% | 28% | 28% | 0.93 | 23% | 157 |
| Rule: vibration | Training | 292 | 55% | 19% | 19% | 0.57 | 41% | 463 |
| Rule: vibration | Validation | 119 | 52% | 15% | 15% | 0.50 | 42% | 165 |
| Rule: vibration | Pilot | 39 | 46% | 31% | 31% | 0.37 | 51% | 55 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 44% | 19% | 19% | 0.27 | 55% | 239 |
| Rule: vibration | Stress | 41 | 51% | 29% | 29% | 0.50 | 45% | 60 |
| Rule: vibration | Memoryless | 61 | 39% | 18% | 18% | 0.36 | 44% | 65 |
| Rule: vibration | Irregular | 57 | 44% | 16% | 16% | 0.33 | 39% | 72 |
| Rule: vibration_z | Training | 292 | 46% | 21% | 21% | 0.48 | 42% | 402 |
| Rule: vibration_z | Validation | 119 | 50% | 24% | 24% | 0.53 | 40% | 176 |
| Rule: vibration_z | Pilot | 39 | 51% | 23% | 23% | 0.44 | 43% | 52 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 50% | 19% | 19% | 0.45 | 43% | 312 |
| Rule: vibration_z | Stress | 41 | 46% | 24% | 24% | 0.43 | 44% | 52 |
| Rule: vibration_z | Memoryless | 61 | 46% | 18% | 18% | 0.39 | 44% | 67 |
| Rule: vibration_z | Irregular | 57 | 56% | 26% | 26% | 0.70 | 27% | 123 |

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

| Model | Data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Brier | Brier of constant |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 0.840 | 0.148 | 0.961 | 0.731 | 0.806 | 0.766 | 0.059 | 0.126 |
| Random Forest | Validation | 0.570 | 0.144 | 0.870 | 0.517 | 0.591 | 0.551 | 0.087 | 0.124 |
| Random Forest | Pilot | 0.604 | 0.143 | 0.867 | 0.536 | 0.594 | 0.564 | 0.084 | 0.123 |
| Random Forest | Replicates 1-3 (mean) | 0.546 | 0.141 | 0.866 | 0.569 | 0.463 | 0.510 | 0.089 | 0.121 |
| Random Forest | Stress | 0.430 | 0.148 | 0.819 | 0.505 | 0.301 | 0.377 | 0.105 | 0.126 |
| Random Forest | Memoryless | 0.601 | 0.147 | 0.884 | 0.537 | 0.648 | 0.587 | 0.083 | 0.126 |
| Random Forest | Irregular | 0.556 | 0.100 | 0.900 | 0.516 | 0.626 | 0.566 | 0.061 | 0.092 |
| XGBoost | Training | 0.733 | 0.148 | 0.937 | 0.555 | 0.838 | 0.665 | 0.072 | 0.126 |
| XGBoost | Validation | 0.529 | 0.144 | 0.862 | 0.439 | 0.646 | 0.520 | 0.092 | 0.124 |
| XGBoost | Pilot | 0.564 | 0.143 | 0.867 | 0.397 | 0.738 | 0.516 | 0.087 | 0.123 |
| XGBoost | Replicates 1-3 (mean) | 0.524 | 0.141 | 0.870 | 0.452 | 0.646 | 0.532 | 0.089 | 0.121 |
| XGBoost | Stress | 0.472 | 0.148 | 0.827 | 0.647 | 0.200 | 0.306 | 0.112 | 0.126 |
| XGBoost | Memoryless | 0.609 | 0.147 | 0.888 | 0.458 | 0.797 | 0.582 | 0.084 | 0.126 |
| XGBoost | Irregular | 0.534 | 0.100 | 0.901 | 0.392 | 0.734 | 0.511 | 0.064 | 0.092 |
| Logistic regression | Training | 0.551 | 0.148 | 0.875 | 0.512 | 0.623 | 0.561 | 0.091 | 0.126 |
| Logistic regression | Validation | 0.557 | 0.144 | 0.866 | 0.474 | 0.644 | 0.544 | 0.088 | 0.124 |
| Logistic regression | Pilot | 0.503 | 0.143 | 0.864 | 0.517 | 0.603 | 0.556 | 0.092 | 0.123 |
| Logistic regression | Replicates 1-3 (mean) | 0.487 | 0.141 | 0.854 | 0.512 | 0.495 | 0.502 | 0.096 | 0.121 |
| Logistic regression | Stress | 0.377 | 0.148 | 0.794 | 0.501 | 0.152 | 0.234 | 0.124 | 0.126 |
| Logistic regression | Memoryless | 0.556 | 0.147 | 0.879 | 0.497 | 0.658 | 0.567 | 0.089 | 0.126 |
| Logistic regression | Irregular | 0.494 | 0.100 | 0.880 | 0.432 | 0.614 | 0.507 | 0.066 | 0.092 |
| LSTM | Training | 0.609 | 0.149 | 0.895 | 0.600 | 0.566 | 0.548 | 0.088 | 0.127 |
| LSTM | Validation | 0.510 | 0.144 | 0.821 | 0.456 | 0.518 | 0.449 | 0.097 | 0.123 |
| LSTM | Pilot | 0.541 | 0.146 | 0.846 | 0.483 | 0.607 | 0.538 | 0.093 | 0.125 |
| LSTM | Replicates 1-3 (mean) | 0.463 | 0.142 | 0.816 | 0.518 | 0.397 | 0.446 | 0.099 | 0.122 |
| LSTM | Stress | 0.356 | 0.147 | 0.743 | 0.467 | 0.260 | 0.334 | 0.114 | 0.125 |
| LSTM | Memoryless | 0.559 | 0.149 | 0.846 | 0.544 | 0.608 | 0.574 | 0.092 | 0.127 |
| LSTM | Irregular | 0.479 | 0.100 | 0.855 | 0.453 | 0.522 | 0.485 | 0.069 | 0.092 |
| Rule: days since last fault | Training | 0.577 | 0.148 | 0.874 | 0.442 | 0.614 | 0.512 | - | - |
| Rule: days since last fault | Validation | 0.570 | 0.144 | 0.875 | 0.437 | 0.603 | 0.502 | - | - |
| Rule: days since last fault | Pilot | 0.509 | 0.143 | 0.885 | 0.466 | 0.551 | 0.505 | - | - |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.575 | 0.141 | 0.874 | 0.419 | 0.612 | 0.497 | - | - |
| Rule: days since last fault | Stress | 0.587 | 0.148 | 0.874 | 0.457 | 0.634 | 0.531 | - | - |
| Rule: days since last fault | Memoryless | 0.278 | 0.147 | 0.701 | 0.244 | 0.465 | 0.320 | - | - |
| Rule: days since last fault | Irregular | 0.131 | 0.100 | 0.596 | 0.116 | 0.517 | 0.190 | - | - |
| Rule: vibration | Training | 0.323 | 0.148 | 0.666 | 0.302 | 0.401 | 0.338 | - | - |
| Rule: vibration | Validation | 0.352 | 0.144 | 0.693 | 0.322 | 0.395 | 0.320 | - | - |
| Rule: vibration | Pilot | 0.397 | 0.143 | 0.689 | 0.242 | 0.520 | 0.330 | - | - |
| Rule: vibration | Replicates 1-3 (mean) | 0.336 | 0.141 | 0.687 | 0.308 | 0.428 | 0.353 | - | - |
| Rule: vibration | Stress | 0.285 | 0.148 | 0.671 | 0.237 | 0.477 | 0.316 | - | - |
| Rule: vibration | Memoryless | 0.353 | 0.147 | 0.699 | 0.307 | 0.480 | 0.375 | - | - |
| Rule: vibration | Irregular | 0.308 | 0.100 | 0.700 | 0.247 | 0.474 | 0.325 | - | - |
| Rule: vibration_z | Training | 0.272 | 0.148 | 0.660 | 0.270 | 0.436 | 0.333 | - | - |
| Rule: vibration_z | Validation | 0.316 | 0.144 | 0.683 | 0.300 | 0.425 | 0.344 | - | - |
| Rule: vibration_z | Pilot | 0.347 | 0.143 | 0.701 | 0.318 | 0.458 | 0.375 | - | - |
| Rule: vibration_z | Replicates 1-3 (mean) | 0.319 | 0.141 | 0.685 | 0.291 | 0.404 | 0.332 | - | - |
| Rule: vibration_z | Stress | 0.314 | 0.148 | 0.674 | 0.292 | 0.387 | 0.333 | - | - |
| Rule: vibration_z | Memoryless | 0.336 | 0.147 | 0.701 | 0.359 | 0.395 | 0.376 | - | - |
| Rule: vibration_z | Irregular | 0.282 | 0.100 | 0.679 | 0.188 | 0.522 | 0.276 | - | - |

### 7 days, alerts, variant A

| Model | Data | Fault events | Detected | Warned >= 3.5 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 89% | 55% | 0% | 0.22 | 73% | 460 |
| Random Forest | Validation | 119 | 74% | 23% | 0% | 0.51 | 49% | 209 |
| Random Forest | Pilot | 39 | 69% | 31% | 0% | 0.44 | 51% | 61 |
| Random Forest | Replicates 1-3 (mean) | 237 | 56% | 23% | 0% | 0.27 | 58% | 285 |
| Random Forest | Stress | 41 | 27% | 15% | 0% | 0.27 | 39% | 39 |
| Random Forest | Memoryless | 61 | 72% | 31% | 0% | 0.47 | 51% | 103 |
| Random Forest | Irregular | 57 | 75% | 30% | 0% | 0.33 | 52% | 95 |
| XGBoost | Training | 292 | 85% | 43% | 0% | 0.35 | 62% | 487 |
| XGBoost | Validation | 119 | 64% | 22% | 0% | 0.48 | 47% | 195 |
| XGBoost | Pilot | 39 | 85% | 41% | 0% | 0.49 | 55% | 75 |
| XGBoost | Replicates 1-3 (mean) | 237 | 63% | 28% | 0% | 0.39 | 53% | 358 |
| XGBoost | Stress | 41 | 7% | 5% | 0% | 0.00 | 100% | 8 |
| XGBoost | Memoryless | 61 | 77% | 44% | 0% | 0.55 | 48% | 115 |
| XGBoost | Irregular | 57 | 74% | 30% | 0% | 0.38 | 47% | 107 |
| Logistic regression | Training | 292 | 60% | 25% | 0% | 0.25 | 64% | 380 |
| Logistic regression | Validation | 119 | 62% | 26% | 0% | 0.38 | 53% | 174 |
| Logistic regression | Pilot | 39 | 51% | 15% | 0% | 0.23 | 61% | 44 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 43% | 11% | 0% | 0.18 | 61% | 234 |
| Logistic regression | Stress | 41 | 7% | 2% | 0% | 0.08 | 44% | 11 |
| Logistic regression | Memoryless | 61 | 54% | 28% | 0% | 0.20 | 69% | 75 |
| Logistic regression | Irregular | 57 | 58% | 23% | 0% | 0.24 | 54% | 77 |
| LSTM | Training | 292 | 68% | 35% | 0% | 0.33 | 59% | 429 |
| LSTM | Validation | 119 | 45% | 19% | 0% | 0.37 | 44% | 148 |
| LSTM | Pilot | 39 | 69% | 26% | 0% | 0.41 | 53% | 57 |
| LSTM | Replicates 1-3 (mean) | 237 | 44% | 15% | 0% | 0.23 | 55% | 237 |
| LSTM | Stress | 41 | 20% | 10% | 0% | 0.13 | 50% | 23 |
| LSTM | Memoryless | 61 | 67% | 33% | 0% | 0.26 | 64% | 84 |
| LSTM | Irregular | 57 | 60% | 21% | 0% | 0.23 | 56% | 75 |
| Rule: days since last fault | Training | 292 | 57% | 36% | 0% | 0.37 | 50% | 339 |
| Rule: days since last fault | Validation | 119 | 60% | 26% | 0% | 0.41 | 48% | 154 |
| Rule: days since last fault | Pilot | 39 | 51% | 15% | 0% | 0.36 | 48% | 45 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 57% | 24% | 0% | 0.50 | 42% | 337 |
| Rule: days since last fault | Stress | 41 | 63% | 27% | 0% | 0.45 | 47% | 55 |
| Rule: days since last fault | Memoryless | 61 | 46% | 20% | 0% | 0.90 | 25% | 117 |
| Rule: days since last fault | Irregular | 57 | 51% | 26% | 0% | 1.70 | 12% | 253 |
| Rule: vibration | Training | 292 | 43% | 20% | 0% | 0.54 | 34% | 408 |
| Rule: vibration | Validation | 119 | 45% | 18% | 0% | 0.51 | 36% | 159 |
| Rule: vibration | Pilot | 39 | 46% | 10% | 0% | 0.67 | 31% | 65 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 40% | 16% | 0% | 0.43 | 36% | 280 |
| Rule: vibration | Stress | 41 | 37% | 15% | 0% | 0.64 | 27% | 61 |
| Rule: vibration | Memoryless | 61 | 36% | 16% | 0% | 0.46 | 33% | 72 |
| Rule: vibration | Irregular | 57 | 42% | 16% | 0% | 0.42 | 31% | 82 |
| Rule: vibration_z | Training | 292 | 29% | 13% | 0% | 0.40 | 33% | 308 |
| Rule: vibration_z | Validation | 119 | 32% | 10% | 0% | 0.50 | 29% | 143 |
| Rule: vibration_z | Pilot | 39 | 36% | 21% | 0% | 0.46 | 33% | 48 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 31% | 11% | 0% | 0.26 | 43% | 187 |
| Rule: vibration_z | Stress | 41 | 29% | 10% | 0% | 0.20 | 50% | 30 |
| Rule: vibration_z | Memoryless | 61 | 25% | 10% | 0% | 0.15 | 52% | 35 |
| Rule: vibration_z | Irregular | 57 | 35% | 21% | 0% | 0.37 | 30% | 73 |

### 7 days, row level, variant B

| Model | Data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Brier | Brier of constant |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 0.838 | 0.148 | 0.960 | 0.680 | 0.844 | 0.750 | 0.059 | 0.126 |
| Random Forest | Validation | 0.565 | 0.144 | 0.866 | 0.475 | 0.618 | 0.530 | 0.087 | 0.124 |
| Random Forest | Pilot | 0.602 | 0.143 | 0.864 | 0.499 | 0.649 | 0.564 | 0.084 | 0.123 |
| Random Forest | Replicates 1-3 (mean) | 0.539 | 0.141 | 0.862 | 0.514 | 0.527 | 0.520 | 0.090 | 0.121 |
| Random Forest | Stress | 0.442 | 0.148 | 0.820 | 0.480 | 0.409 | 0.442 | 0.104 | 0.126 |
| Random Forest | Memoryless | 0.593 | 0.147 | 0.879 | 0.489 | 0.704 | 0.577 | 0.085 | 0.126 |
| Random Forest | Irregular | 0.555 | 0.100 | 0.897 | 0.465 | 0.663 | 0.546 | 0.062 | 0.092 |
| XGBoost | Training | 0.716 | 0.148 | 0.930 | 0.545 | 0.787 | 0.622 | 0.075 | 0.126 |
| XGBoost | Validation | 0.534 | 0.144 | 0.859 | 0.405 | 0.629 | 0.467 | 0.092 | 0.124 |
| XGBoost | Pilot | 0.550 | 0.143 | 0.858 | 0.397 | 0.731 | 0.515 | 0.089 | 0.123 |
| XGBoost | Replicates 1-3 (mean) | 0.508 | 0.141 | 0.859 | 0.436 | 0.614 | 0.510 | 0.091 | 0.121 |
| XGBoost | Stress | 0.448 | 0.148 | 0.825 | 0.557 | 0.290 | 0.381 | 0.111 | 0.126 |
| XGBoost | Memoryless | 0.603 | 0.147 | 0.881 | 0.432 | 0.795 | 0.560 | 0.086 | 0.126 |
| XGBoost | Irregular | 0.529 | 0.100 | 0.894 | 0.388 | 0.726 | 0.506 | 0.064 | 0.092 |
| Logistic regression | Training | 0.553 | 0.148 | 0.875 | 0.517 | 0.597 | 0.554 | 0.091 | 0.126 |
| Logistic regression | Validation | 0.557 | 0.144 | 0.863 | 0.479 | 0.634 | 0.543 | 0.089 | 0.124 |
| Logistic regression | Pilot | 0.502 | 0.143 | 0.863 | 0.517 | 0.599 | 0.555 | 0.092 | 0.123 |
| Logistic regression | Replicates 1-3 (mean) | 0.484 | 0.141 | 0.851 | 0.517 | 0.477 | 0.495 | 0.096 | 0.121 |
| Logistic regression | Stress | 0.403 | 0.148 | 0.800 | 0.544 | 0.157 | 0.244 | 0.121 | 0.126 |
| Logistic regression | Memoryless | 0.548 | 0.147 | 0.874 | 0.497 | 0.627 | 0.554 | 0.090 | 0.126 |
| Logistic regression | Irregular | 0.496 | 0.100 | 0.880 | 0.441 | 0.602 | 0.509 | 0.066 | 0.092 |
| LSTM | Training | 0.590 | 0.149 | 0.886 | 0.544 | 0.618 | 0.577 | 0.089 | 0.127 |
| LSTM | Validation | 0.508 | 0.144 | 0.824 | 0.414 | 0.601 | 0.486 | 0.097 | 0.123 |
| LSTM | Pilot | 0.544 | 0.146 | 0.847 | 0.454 | 0.658 | 0.537 | 0.092 | 0.125 |
| LSTM | Replicates 1-3 (mean) | 0.465 | 0.142 | 0.814 | 0.495 | 0.438 | 0.463 | 0.098 | 0.122 |
| LSTM | Stress | 0.383 | 0.147 | 0.757 | 0.473 | 0.317 | 0.380 | 0.111 | 0.125 |
| LSTM | Memoryless | 0.534 | 0.149 | 0.836 | 0.491 | 0.609 | 0.544 | 0.094 | 0.127 |
| LSTM | Irregular | 0.500 | 0.100 | 0.850 | 0.424 | 0.546 | 0.478 | 0.068 | 0.092 |
| Rule: days since last fault | Training | 0.577 | 0.148 | 0.874 | 0.442 | 0.614 | 0.512 | - | - |
| Rule: days since last fault | Validation | 0.570 | 0.144 | 0.875 | 0.437 | 0.603 | 0.502 | - | - |
| Rule: days since last fault | Pilot | 0.509 | 0.143 | 0.885 | 0.466 | 0.551 | 0.505 | - | - |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.575 | 0.141 | 0.874 | 0.419 | 0.612 | 0.497 | - | - |
| Rule: days since last fault | Stress | 0.587 | 0.148 | 0.874 | 0.457 | 0.634 | 0.531 | - | - |
| Rule: days since last fault | Memoryless | 0.278 | 0.147 | 0.701 | 0.244 | 0.465 | 0.320 | - | - |
| Rule: days since last fault | Irregular | 0.131 | 0.100 | 0.596 | 0.116 | 0.517 | 0.190 | - | - |
| Rule: vibration | Training | 0.323 | 0.148 | 0.666 | 0.302 | 0.401 | 0.338 | - | - |
| Rule: vibration | Validation | 0.352 | 0.144 | 0.693 | 0.322 | 0.395 | 0.320 | - | - |
| Rule: vibration | Pilot | 0.397 | 0.143 | 0.689 | 0.242 | 0.520 | 0.330 | - | - |
| Rule: vibration | Replicates 1-3 (mean) | 0.336 | 0.141 | 0.687 | 0.308 | 0.428 | 0.353 | - | - |
| Rule: vibration | Stress | 0.285 | 0.148 | 0.671 | 0.237 | 0.477 | 0.316 | - | - |
| Rule: vibration | Memoryless | 0.353 | 0.147 | 0.699 | 0.307 | 0.480 | 0.375 | - | - |
| Rule: vibration | Irregular | 0.308 | 0.100 | 0.700 | 0.247 | 0.474 | 0.325 | - | - |
| Rule: vibration_z | Training | 0.272 | 0.148 | 0.660 | 0.270 | 0.436 | 0.333 | - | - |
| Rule: vibration_z | Validation | 0.316 | 0.144 | 0.683 | 0.300 | 0.425 | 0.344 | - | - |
| Rule: vibration_z | Pilot | 0.347 | 0.143 | 0.701 | 0.318 | 0.458 | 0.375 | - | - |
| Rule: vibration_z | Replicates 1-3 (mean) | 0.319 | 0.141 | 0.685 | 0.291 | 0.404 | 0.332 | - | - |
| Rule: vibration_z | Stress | 0.314 | 0.148 | 0.674 | 0.292 | 0.387 | 0.333 | - | - |
| Rule: vibration_z | Memoryless | 0.336 | 0.147 | 0.701 | 0.359 | 0.395 | 0.376 | - | - |
| Rule: vibration_z | Irregular | 0.282 | 0.100 | 0.679 | 0.188 | 0.522 | 0.276 | - | - |

### 7 days, alerts, variant B

| Model | Data | Fault events | Detected | Warned >= 3.5 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 88% | 59% | 0% | 0.22 | 73% | 458 |
| Random Forest | Validation | 119 | 65% | 28% | 0% | 0.45 | 49% | 197 |
| Random Forest | Pilot | 39 | 74% | 33% | 0% | 0.41 | 55% | 62 |
| Random Forest | Replicates 1-3 (mean) | 237 | 57% | 27% | 0% | 0.30 | 56% | 296 |
| Random Forest | Stress | 41 | 27% | 15% | 0% | 0.25 | 41% | 42 |
| Random Forest | Memoryless | 61 | 72% | 33% | 0% | 0.45 | 53% | 103 |
| Random Forest | Irregular | 57 | 70% | 33% | 0% | 0.33 | 49% | 95 |
| XGBoost | Training | 292 | 84% | 43% | 0% | 0.42 | 57% | 512 |
| XGBoost | Validation | 119 | 58% | 22% | 0% | 0.47 | 45% | 187 |
| XGBoost | Pilot | 39 | 77% | 31% | 0% | 0.55 | 48% | 74 |
| XGBoost | Replicates 1-3 (mean) | 237 | 56% | 21% | 0% | 0.35 | 51% | 309 |
| XGBoost | Stress | 41 | 10% | 2% | 0% | 0.05 | 57% | 10 |
| XGBoost | Memoryless | 61 | 72% | 36% | 0% | 0.58 | 45% | 115 |
| XGBoost | Irregular | 57 | 67% | 33% | 0% | 0.35 | 48% | 102 |
| Logistic regression | Training | 292 | 64% | 25% | 0% | 0.29 | 61% | 389 |
| Logistic regression | Validation | 119 | 63% | 21% | 0% | 0.50 | 46% | 197 |
| Logistic regression | Pilot | 39 | 51% | 13% | 0% | 0.24 | 59% | 44 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 43% | 12% | 0% | 0.18 | 61% | 228 |
| Logistic regression | Stress | 41 | 7% | 2% | 0% | 0.11 | 36% | 15 |
| Logistic regression | Memoryless | 61 | 54% | 31% | 0% | 0.18 | 70% | 73 |
| Logistic regression | Irregular | 57 | 58% | 18% | 0% | 0.23 | 57% | 75 |
| LSTM | Training | 292 | 65% | 28% | 0% | 0.38 | 54% | 441 |
| LSTM | Validation | 119 | 52% | 24% | 0% | 0.52 | 42% | 193 |
| LSTM | Pilot | 39 | 69% | 31% | 0% | 0.55 | 44% | 65 |
| LSTM | Replicates 1-3 (mean) | 237 | 46% | 18% | 0% | 0.28 | 51% | 269 |
| LSTM | Stress | 41 | 27% | 15% | 0% | 0.13 | 58% | 25 |
| LSTM | Memoryless | 61 | 64% | 34% | 0% | 0.41 | 51% | 90 |
| LSTM | Irregular | 57 | 61% | 19% | 0% | 0.27 | 51% | 81 |
| Rule: days since last fault | Training | 292 | 57% | 36% | 0% | 0.37 | 50% | 339 |
| Rule: days since last fault | Validation | 119 | 60% | 26% | 0% | 0.41 | 48% | 154 |
| Rule: days since last fault | Pilot | 39 | 51% | 15% | 0% | 0.36 | 48% | 45 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 57% | 24% | 0% | 0.50 | 42% | 337 |
| Rule: days since last fault | Stress | 41 | 63% | 27% | 0% | 0.45 | 47% | 55 |
| Rule: days since last fault | Memoryless | 61 | 46% | 20% | 0% | 0.90 | 25% | 117 |
| Rule: days since last fault | Irregular | 57 | 51% | 26% | 0% | 1.70 | 12% | 253 |
| Rule: vibration | Training | 292 | 43% | 20% | 0% | 0.54 | 34% | 408 |
| Rule: vibration | Validation | 119 | 45% | 18% | 0% | 0.51 | 36% | 159 |
| Rule: vibration | Pilot | 39 | 46% | 10% | 0% | 0.67 | 31% | 65 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 40% | 16% | 0% | 0.43 | 36% | 280 |
| Rule: vibration | Stress | 41 | 37% | 15% | 0% | 0.64 | 27% | 61 |
| Rule: vibration | Memoryless | 61 | 36% | 16% | 0% | 0.46 | 33% | 72 |
| Rule: vibration | Irregular | 57 | 42% | 16% | 0% | 0.42 | 31% | 82 |
| Rule: vibration_z | Training | 292 | 29% | 13% | 0% | 0.40 | 33% | 308 |
| Rule: vibration_z | Validation | 119 | 32% | 10% | 0% | 0.50 | 29% | 143 |
| Rule: vibration_z | Pilot | 39 | 36% | 21% | 0% | 0.46 | 33% | 48 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 31% | 11% | 0% | 0.26 | 43% | 187 |
| Rule: vibration_z | Stress | 41 | 29% | 10% | 0% | 0.20 | 50% | 30 |
| Rule: vibration_z | Memoryless | 61 | 25% | 10% | 0% | 0.15 | 52% | 35 |
| Rule: vibration_z | Irregular | 57 | 35% | 21% | 0% | 0.37 | 30% | 73 |

### 3 days, row level, variant A

| Model | Data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Brier | Brier of constant |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 0.753 | 0.063 | 0.977 | 0.707 | 0.665 | 0.685 | 0.032 | 0.059 |
| Random Forest | Validation | 0.437 | 0.061 | 0.909 | 0.461 | 0.481 | 0.470 | 0.043 | 0.057 |
| Random Forest | Pilot | 0.439 | 0.060 | 0.920 | 0.487 | 0.475 | 0.481 | 0.042 | 0.057 |
| Random Forest | Replicates 1-3 (mean) | 0.383 | 0.060 | 0.900 | 0.472 | 0.306 | 0.371 | 0.045 | 0.056 |
| Random Forest | Stress | 0.247 | 0.062 | 0.847 | 0.381 | 0.107 | 0.168 | 0.053 | 0.058 |
| Random Forest | Memoryless | 0.409 | 0.062 | 0.912 | 0.460 | 0.435 | 0.447 | 0.045 | 0.058 |
| Random Forest | Irregular | 0.396 | 0.043 | 0.931 | 0.408 | 0.440 | 0.423 | 0.032 | 0.041 |
| XGBoost | Training | 0.598 | 0.063 | 0.953 | 0.333 | 0.667 | 0.443 | 0.038 | 0.059 |
| XGBoost | Validation | 0.406 | 0.061 | 0.903 | 0.432 | 0.518 | 0.348 | 0.045 | 0.057 |
| XGBoost | Pilot | 0.353 | 0.060 | 0.910 | 0.286 | 0.749 | 0.414 | 0.045 | 0.057 |
| XGBoost | Replicates 1-3 (mean) | 0.347 | 0.060 | 0.898 | 0.307 | 0.569 | 0.398 | 0.046 | 0.056 |
| XGBoost | Stress | 0.239 | 0.062 | 0.846 | 0.288 | 0.260 | 0.273 | 0.053 | 0.058 |
| XGBoost | Memoryless | 0.389 | 0.062 | 0.907 | 0.276 | 0.733 | 0.401 | 0.045 | 0.058 |
| XGBoost | Irregular | 0.383 | 0.043 | 0.937 | 0.284 | 0.764 | 0.414 | 0.032 | 0.041 |
| Logistic regression | Training | 0.441 | 0.063 | 0.913 | 0.493 | 0.401 | 0.440 | 0.045 | 0.059 |
| Logistic regression | Validation | 0.459 | 0.061 | 0.915 | 0.451 | 0.474 | 0.458 | 0.042 | 0.057 |
| Logistic regression | Pilot | 0.371 | 0.060 | 0.917 | 0.440 | 0.354 | 0.392 | 0.046 | 0.057 |
| Logistic regression | Replicates 1-3 (mean) | 0.358 | 0.060 | 0.899 | 0.459 | 0.282 | 0.347 | 0.047 | 0.056 |
| Logistic regression | Stress | 0.228 | 0.062 | 0.841 | 0.216 | 0.030 | 0.052 | 0.058 | 0.058 |
| Logistic regression | Memoryless | 0.383 | 0.062 | 0.912 | 0.441 | 0.385 | 0.411 | 0.046 | 0.058 |
| Logistic regression | Irregular | 0.375 | 0.043 | 0.921 | 0.399 | 0.398 | 0.399 | 0.032 | 0.041 |
| LSTM | Training | 0.506 | 0.064 | 0.940 | 0.530 | 0.460 | 0.491 | 0.044 | 0.060 |
| LSTM | Validation | 0.377 | 0.060 | 0.869 | 0.399 | 0.463 | 0.420 | 0.047 | 0.057 |
| LSTM | Pilot | 0.430 | 0.063 | 0.894 | 0.422 | 0.542 | 0.474 | 0.045 | 0.059 |
| LSTM | Replicates 1-3 (mean) | 0.341 | 0.060 | 0.866 | 0.441 | 0.289 | 0.346 | 0.048 | 0.056 |
| LSTM | Stress | 0.261 | 0.062 | 0.829 | 0.395 | 0.123 | 0.187 | 0.053 | 0.058 |
| LSTM | Memoryless | 0.343 | 0.063 | 0.871 | 0.390 | 0.384 | 0.387 | 0.049 | 0.059 |
| LSTM | Irregular | 0.358 | 0.043 | 0.907 | 0.361 | 0.370 | 0.365 | 0.034 | 0.042 |
| Rule: days since last fault | Training | 0.354 | 0.063 | 0.864 | 0.297 | 0.453 | 0.345 | - | - |
| Rule: days since last fault | Validation | 0.351 | 0.061 | 0.867 | 0.274 | 0.393 | 0.292 | - | - |
| Rule: days since last fault | Pilot | 0.274 | 0.060 | 0.875 | 0.269 | 0.330 | 0.296 | - | - |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.359 | 0.060 | 0.866 | 0.250 | 0.442 | 0.318 | - | - |
| Rule: days since last fault | Stress | 0.360 | 0.062 | 0.868 | 0.283 | 0.431 | 0.342 | - | - |
| Rule: days since last fault | Memoryless | 0.147 | 0.062 | 0.707 | 0.114 | 0.359 | 0.173 | - | - |
| Rule: days since last fault | Irregular | 0.068 | 0.043 | 0.604 | 0.043 | 0.380 | 0.077 | - | - |
| Rule: vibration | Training | 0.217 | 0.063 | 0.699 | 0.323 | 0.259 | 0.287 | - | - |
| Rule: vibration | Validation | 0.240 | 0.061 | 0.740 | 0.319 | 0.265 | 0.283 | - | - |
| Rule: vibration | Pilot | 0.272 | 0.060 | 0.715 | 0.283 | 0.366 | 0.319 | - | - |
| Rule: vibration | Replicates 1-3 (mean) | 0.209 | 0.060 | 0.712 | 0.320 | 0.252 | 0.282 | - | - |
| Rule: vibration | Stress | 0.164 | 0.062 | 0.693 | 0.303 | 0.187 | 0.232 | - | - |
| Rule: vibration | Memoryless | 0.211 | 0.062 | 0.722 | 0.303 | 0.267 | 0.284 | - | - |
| Rule: vibration | Irregular | 0.202 | 0.043 | 0.717 | 0.315 | 0.293 | 0.304 | - | - |
| Rule: vibration_z | Training | 0.154 | 0.063 | 0.690 | 0.199 | 0.267 | 0.219 | - | - |
| Rule: vibration_z | Validation | 0.198 | 0.061 | 0.726 | 0.223 | 0.245 | 0.214 | - | - |
| Rule: vibration_z | Pilot | 0.207 | 0.060 | 0.732 | 0.213 | 0.293 | 0.246 | - | - |
| Rule: vibration_z | Replicates 1-3 (mean) | 0.196 | 0.060 | 0.711 | 0.276 | 0.195 | 0.225 | - | - |
| Rule: vibration_z | Stress | 0.193 | 0.062 | 0.687 | 0.413 | 0.120 | 0.186 | - | - |
| Rule: vibration_z | Memoryless | 0.196 | 0.062 | 0.723 | 0.296 | 0.177 | 0.221 | - | - |
| Rule: vibration_z | Irregular | 0.180 | 0.043 | 0.693 | 0.252 | 0.232 | 0.241 | - | - |

### 3 days, alerts, variant A

| Model | Data | Fault events | Detected | Warned >= 1.5 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 75% | 41% | n/a | 0.21 | 69% | 428 |
| Random Forest | Validation | 119 | 53% | 20% | n/a | 0.43 | 43% | 189 |
| Random Forest | Pilot | 39 | 46% | 23% | n/a | 0.21 | 58% | 44 |
| Random Forest | Replicates 1-3 (mean) | 237 | 32% | 14% | n/a | 0.20 | 50% | 207 |
| Random Forest | Stress | 41 | 5% | 0% | n/a | 0.12 | 20% | 15 |
| Random Forest | Memoryless | 61 | 41% | 20% | n/a | 0.32 | 45% | 77 |
| Random Forest | Irregular | 57 | 44% | 19% | n/a | 0.30 | 39% | 82 |
| XGBoost | Training | 292 | 70% | 36% | n/a | 0.54 | 45% | 556 |
| XGBoost | Validation | 119 | 47% | 24% | n/a | 0.56 | 34% | 209 |
| XGBoost | Pilot | 39 | 64% | 33% | n/a | 0.67 | 39% | 82 |
| XGBoost | Replicates 1-3 (mean) | 237 | 42% | 17% | n/a | 0.43 | 38% | 345 |
| XGBoost | Stress | 41 | 17% | 0% | n/a | 0.12 | 47% | 18 |
| XGBoost | Memoryless | 61 | 69% | 46% | n/a | 0.75 | 39% | 148 |
| XGBoost | Irregular | 57 | 68% | 44% | n/a | 0.48 | 39% | 126 |
| Logistic regression | Training | 292 | 49% | 21% | n/a | 0.30 | 51% | 378 |
| Logistic regression | Validation | 119 | 55% | 22% | n/a | 0.47 | 42% | 192 |
| Logistic regression | Pilot | 39 | 44% | 18% | n/a | 0.30 | 47% | 48 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 36% | 14% | n/a | 0.25 | 47% | 246 |
| Logistic regression | Stress | 41 | 10% | 2% | n/a | 0.11 | 36% | 13 |
| Logistic regression | Memoryless | 61 | 51% | 26% | n/a | 0.37 | 46% | 87 |
| Logistic regression | Irregular | 57 | 47% | 26% | n/a | 0.30 | 41% | 89 |
| LSTM | Training | 292 | 48% | 19% | n/a | 0.27 | 54% | 365 |
| LSTM | Validation | 119 | 46% | 21% | n/a | 0.49 | 37% | 185 |
| LSTM | Pilot | 39 | 59% | 18% | n/a | 0.48 | 43% | 59 |
| LSTM | Replicates 1-3 (mean) | 237 | 27% | 11% | n/a | 0.16 | 51% | 181 |
| LSTM | Stress | 41 | 10% | 2% | n/a | 0.05 | 57% | 10 |
| LSTM | Memoryless | 61 | 38% | 13% | n/a | 0.33 | 42% | 73 |
| LSTM | Irregular | 57 | 35% | 14% | n/a | 0.22 | 41% | 64 |
| Rule: days since last fault | Training | 292 | 32% | 19% | n/a | 0.42 | 33% | 286 |
| Rule: days since last fault | Validation | 119 | 34% | 16% | n/a | 0.43 | 32% | 128 |
| Rule: days since last fault | Pilot | 39 | 23% | 8% | n/a | 0.35 | 29% | 32 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 38% | 20% | n/a | 0.50 | 32% | 292 |
| Rule: days since last fault | Stress | 41 | 37% | 24% | n/a | 0.37 | 38% | 39 |
| Rule: days since last fault | Memoryless | 61 | 33% | 13% | n/a | 1.49 | 12% | 167 |
| Rule: days since last fault | Irregular | 57 | 35% | 9% | n/a | 3.53 | 4% | 485 |
| Rule: vibration | Training | 292 | 31% | 18% | n/a | 0.47 | 30% | 374 |
| Rule: vibration | Validation | 119 | 31% | 17% | n/a | 0.44 | 30% | 147 |
| Rule: vibration | Pilot | 39 | 38% | 26% | n/a | 0.70 | 25% | 68 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 31% | 12% | n/a | 0.48 | 29% | 290 |
| Rule: vibration | Stress | 41 | 27% | 10% | n/a | 0.39 | 31% | 42 |
| Rule: vibration | Memoryless | 61 | 30% | 13% | n/a | 0.47 | 28% | 76 |
| Rule: vibration | Irregular | 57 | 33% | 16% | n/a | 0.42 | 26% | 83 |
| Rule: vibration_z | Training | 292 | 21% | 10% | n/a | 0.46 | 22% | 315 |
| Rule: vibration_z | Validation | 119 | 22% | 8% | n/a | 0.48 | 22% | 133 |
| Rule: vibration_z | Pilot | 39 | 28% | 15% | n/a | 0.67 | 21% | 61 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 19% | 11% | n/a | 0.29 | 29% | 190 |
| Rule: vibration_z | Stress | 41 | 10% | 2% | n/a | 0.09 | 40% | 14 |
| Rule: vibration_z | Memoryless | 61 | 18% | 8% | n/a | 0.23 | 33% | 42 |
| Rule: vibration_z | Irregular | 57 | 23% | 14% | n/a | 0.33 | 23% | 64 |

### 3 days, row level, variant B

| Model | Data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Brier | Brier of constant |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 0.738 | 0.063 | 0.976 | 0.686 | 0.657 | 0.671 | 0.033 | 0.059 |
| Random Forest | Validation | 0.429 | 0.061 | 0.906 | 0.440 | 0.482 | 0.458 | 0.043 | 0.057 |
| Random Forest | Pilot | 0.435 | 0.060 | 0.916 | 0.486 | 0.449 | 0.467 | 0.042 | 0.057 |
| Random Forest | Replicates 1-3 (mean) | 0.376 | 0.060 | 0.894 | 0.473 | 0.312 | 0.376 | 0.045 | 0.056 |
| Random Forest | Stress | 0.249 | 0.062 | 0.846 | 0.420 | 0.119 | 0.186 | 0.053 | 0.058 |
| Random Forest | Memoryless | 0.399 | 0.062 | 0.905 | 0.457 | 0.438 | 0.447 | 0.045 | 0.058 |
| Random Forest | Irregular | 0.399 | 0.043 | 0.931 | 0.430 | 0.456 | 0.442 | 0.031 | 0.041 |
| XGBoost | Training | 0.586 | 0.063 | 0.949 | 0.260 | 0.665 | 0.373 | 0.047 | 0.059 |
| XGBoost | Validation | 0.390 | 0.061 | 0.895 | 0.192 | 0.506 | 0.277 | 0.054 | 0.057 |
| XGBoost | Pilot | 0.371 | 0.060 | 0.909 | 0.234 | 0.844 | 0.367 | 0.050 | 0.057 |
| XGBoost | Replicates 1-3 (mean) | 0.343 | 0.060 | 0.892 | 0.256 | 0.674 | 0.371 | 0.048 | 0.056 |
| XGBoost | Stress | 0.251 | 0.062 | 0.851 | 0.263 | 0.459 | 0.335 | 0.053 | 0.058 |
| XGBoost | Memoryless | 0.379 | 0.062 | 0.901 | 0.227 | 0.799 | 0.353 | 0.052 | 0.058 |
| XGBoost | Irregular | 0.370 | 0.043 | 0.934 | 0.239 | 0.836 | 0.372 | 0.035 | 0.041 |
| Logistic regression | Training | 0.439 | 0.063 | 0.912 | 0.448 | 0.463 | 0.455 | 0.045 | 0.059 |
| Logistic regression | Validation | 0.442 | 0.061 | 0.912 | 0.401 | 0.524 | 0.449 | 0.043 | 0.057 |
| Logistic regression | Pilot | 0.376 | 0.060 | 0.916 | 0.395 | 0.423 | 0.408 | 0.045 | 0.057 |
| Logistic regression | Replicates 1-3 (mean) | 0.344 | 0.060 | 0.889 | 0.405 | 0.349 | 0.372 | 0.047 | 0.056 |
| Logistic regression | Stress | 0.248 | 0.062 | 0.844 | 0.278 | 0.049 | 0.083 | 0.057 | 0.058 |
| Logistic regression | Memoryless | 0.370 | 0.062 | 0.904 | 0.390 | 0.449 | 0.417 | 0.047 | 0.058 |
| Logistic regression | Irregular | 0.372 | 0.043 | 0.918 | 0.357 | 0.459 | 0.402 | 0.032 | 0.041 |
| LSTM | Training | 0.474 | 0.064 | 0.931 | 0.475 | 0.481 | 0.471 | 0.045 | 0.060 |
| LSTM | Validation | 0.388 | 0.060 | 0.875 | 0.367 | 0.493 | 0.394 | 0.047 | 0.057 |
| LSTM | Pilot | 0.428 | 0.063 | 0.915 | 0.395 | 0.529 | 0.452 | 0.046 | 0.059 |
| LSTM | Replicates 1-3 (mean) | 0.333 | 0.060 | 0.869 | 0.398 | 0.321 | 0.352 | 0.047 | 0.056 |
| LSTM | Stress | 0.268 | 0.062 | 0.825 | 0.407 | 0.136 | 0.203 | 0.052 | 0.058 |
| LSTM | Memoryless | 0.372 | 0.063 | 0.887 | 0.417 | 0.459 | 0.437 | 0.047 | 0.059 |
| LSTM | Irregular | 0.367 | 0.043 | 0.914 | 0.388 | 0.446 | 0.415 | 0.033 | 0.042 |
| Rule: days since last fault | Training | 0.354 | 0.063 | 0.864 | 0.297 | 0.453 | 0.345 | - | - |
| Rule: days since last fault | Validation | 0.351 | 0.061 | 0.867 | 0.274 | 0.393 | 0.292 | - | - |
| Rule: days since last fault | Pilot | 0.274 | 0.060 | 0.875 | 0.269 | 0.330 | 0.296 | - | - |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.359 | 0.060 | 0.866 | 0.250 | 0.442 | 0.318 | - | - |
| Rule: days since last fault | Stress | 0.360 | 0.062 | 0.868 | 0.283 | 0.431 | 0.342 | - | - |
| Rule: days since last fault | Memoryless | 0.147 | 0.062 | 0.707 | 0.114 | 0.359 | 0.173 | - | - |
| Rule: days since last fault | Irregular | 0.068 | 0.043 | 0.604 | 0.043 | 0.380 | 0.077 | - | - |
| Rule: vibration | Training | 0.217 | 0.063 | 0.699 | 0.323 | 0.259 | 0.287 | - | - |
| Rule: vibration | Validation | 0.240 | 0.061 | 0.740 | 0.319 | 0.265 | 0.283 | - | - |
| Rule: vibration | Pilot | 0.272 | 0.060 | 0.715 | 0.283 | 0.366 | 0.319 | - | - |
| Rule: vibration | Replicates 1-3 (mean) | 0.209 | 0.060 | 0.712 | 0.320 | 0.252 | 0.282 | - | - |
| Rule: vibration | Stress | 0.164 | 0.062 | 0.693 | 0.303 | 0.187 | 0.232 | - | - |
| Rule: vibration | Memoryless | 0.211 | 0.062 | 0.722 | 0.303 | 0.267 | 0.284 | - | - |
| Rule: vibration | Irregular | 0.202 | 0.043 | 0.717 | 0.315 | 0.293 | 0.304 | - | - |
| Rule: vibration_z | Training | 0.154 | 0.063 | 0.690 | 0.199 | 0.267 | 0.219 | - | - |
| Rule: vibration_z | Validation | 0.198 | 0.061 | 0.726 | 0.223 | 0.245 | 0.214 | - | - |
| Rule: vibration_z | Pilot | 0.207 | 0.060 | 0.732 | 0.213 | 0.293 | 0.246 | - | - |
| Rule: vibration_z | Replicates 1-3 (mean) | 0.196 | 0.060 | 0.711 | 0.276 | 0.195 | 0.225 | - | - |
| Rule: vibration_z | Stress | 0.193 | 0.062 | 0.687 | 0.413 | 0.120 | 0.186 | - | - |
| Rule: vibration_z | Memoryless | 0.196 | 0.062 | 0.723 | 0.296 | 0.177 | 0.221 | - | - |
| Rule: vibration_z | Irregular | 0.180 | 0.043 | 0.693 | 0.252 | 0.232 | 0.241 | - | - |

### 3 days, alerts, variant B

| Model | Data | Fault events | Detected | Warned >= 1.5 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 72% | 39% | n/a | 0.27 | 63% | 461 |
| Random Forest | Validation | 119 | 56% | 27% | n/a | 0.55 | 39% | 216 |
| Random Forest | Pilot | 39 | 51% | 26% | n/a | 0.33 | 49% | 55 |
| Random Forest | Replicates 1-3 (mean) | 237 | 34% | 14% | n/a | 0.28 | 43% | 256 |
| Random Forest | Stress | 41 | 15% | 2% | n/a | 0.17 | 35% | 22 |
| Random Forest | Memoryless | 61 | 52% | 25% | n/a | 0.43 | 43% | 93 |
| Random Forest | Irregular | 57 | 53% | 28% | n/a | 0.32 | 42% | 92 |
| XGBoost | Training | 292 | 38% | 21% | n/a | 0.32 | 43% | 307 |
| XGBoost | Validation | 119 | 27% | 15% | n/a | 0.37 | 31% | 133 |
| XGBoost | Pilot | 39 | 82% | 38% | n/a | 1.40 | 27% | 138 |
| XGBoost | Replicates 1-3 (mean) | 237 | 63% | 28% | n/a | 0.95 | 29% | 607 |
| XGBoost | Stress | 41 | 32% | 12% | n/a | 0.59 | 25% | 66 |
| XGBoost | Memoryless | 61 | 75% | 38% | n/a | 1.47 | 24% | 220 |
| XGBoost | Irregular | 57 | 82% | 40% | n/a | 0.92 | 28% | 192 |
| Logistic regression | Training | 292 | 47% | 20% | n/a | 0.29 | 51% | 363 |
| Logistic regression | Validation | 119 | 50% | 20% | n/a | 0.44 | 41% | 186 |
| Logistic regression | Pilot | 39 | 41% | 15% | n/a | 0.33 | 43% | 50 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 35% | 12% | n/a | 0.28 | 44% | 250 |
| Logistic regression | Stress | 41 | 7% | 2% | n/a | 0.11 | 30% | 12 |
| Logistic regression | Memoryless | 61 | 39% | 21% | n/a | 0.31 | 44% | 78 |
| Logistic regression | Irregular | 57 | 46% | 28% | n/a | 0.29 | 42% | 85 |
| LSTM | Training | 292 | 55% | 23% | n/a | 0.42 | 46% | 455 |
| LSTM | Validation | 119 | 45% | 23% | n/a | 0.49 | 36% | 187 |
| LSTM | Pilot | 39 | 62% | 26% | n/a | 0.59 | 39% | 70 |
| LSTM | Replicates 1-3 (mean) | 237 | 36% | 16% | n/a | 0.32 | 40% | 278 |
| LSTM | Stress | 41 | 12% | 2% | n/a | 0.06 | 56% | 15 |
| LSTM | Memoryless | 61 | 51% | 21% | n/a | 0.42 | 43% | 92 |
| LSTM | Irregular | 57 | 49% | 21% | n/a | 0.28 | 44% | 87 |
| Rule: days since last fault | Training | 292 | 32% | 19% | n/a | 0.42 | 33% | 286 |
| Rule: days since last fault | Validation | 119 | 34% | 16% | n/a | 0.43 | 32% | 128 |
| Rule: days since last fault | Pilot | 39 | 23% | 8% | n/a | 0.35 | 29% | 32 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 38% | 20% | n/a | 0.50 | 32% | 292 |
| Rule: days since last fault | Stress | 41 | 37% | 24% | n/a | 0.37 | 38% | 39 |
| Rule: days since last fault | Memoryless | 61 | 33% | 13% | n/a | 1.49 | 12% | 167 |
| Rule: days since last fault | Irregular | 57 | 35% | 9% | n/a | 3.53 | 4% | 485 |
| Rule: vibration | Training | 292 | 31% | 18% | n/a | 0.47 | 30% | 374 |
| Rule: vibration | Validation | 119 | 31% | 17% | n/a | 0.44 | 30% | 147 |
| Rule: vibration | Pilot | 39 | 38% | 26% | n/a | 0.70 | 25% | 68 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 31% | 12% | n/a | 0.48 | 29% | 290 |
| Rule: vibration | Stress | 41 | 27% | 10% | n/a | 0.39 | 31% | 42 |
| Rule: vibration | Memoryless | 61 | 30% | 13% | n/a | 0.47 | 28% | 76 |
| Rule: vibration | Irregular | 57 | 33% | 16% | n/a | 0.42 | 26% | 83 |
| Rule: vibration_z | Training | 292 | 21% | 10% | n/a | 0.46 | 22% | 315 |
| Rule: vibration_z | Validation | 119 | 22% | 8% | n/a | 0.48 | 22% | 133 |
| Rule: vibration_z | Pilot | 39 | 28% | 15% | n/a | 0.67 | 21% | 61 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 19% | 11% | n/a | 0.29 | 29% | 190 |
| Rule: vibration_z | Stress | 41 | 10% | 2% | n/a | 0.09 | 40% | 14 |
| Rule: vibration_z | Memoryless | 61 | 18% | 8% | n/a | 0.23 | 33% | 42 |
| Rule: vibration_z | Irregular | 57 | 23% | 14% | n/a | 0.33 | 23% | 64 |

## 8. Original against improved models

### 8.1 Same evaluation data (the like-for-like comparison)

The original Phase-1 models (trained on one chiller, their own cleaning, features and thresholds, unchanged) and the Phase-2 models applied to the same chillers. 14 days. There is no original logistic regression model. Original Brier is for the raw probability, new Brier for the calibrated one.

Variant A:

| Model | Data | AP (original -> new) | AP change | ROC-AUC | F1 | Brier | Warned >= 7 d early | False alerts / chiller-month |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Pilot | 0.525 -> 0.701 | +0.176 | 0.731 -> 0.819 | 0.486 -> 0.612 | 0.207 -> 0.146 | 49% -> 38% | 0.81 -> 0.34 |
| Random Forest | Replicates 1-3 (mean) | 0.453 -> 0.659 | +0.206 | 0.675 -> 0.815 | 0.472 -> 0.616 | 0.221 -> 0.150 | 29% -> 29% | 0.94 -> 0.26 |
| Random Forest | Stress | 0.436 -> 0.575 | +0.139 | 0.676 -> 0.763 | 0.493 -> 0.552 | 0.202 -> 0.176 | 27% -> 15% | 0.52 -> 0.19 |
| Random Forest | Memoryless | 0.472 -> 0.717 | +0.245 | 0.692 -> 0.833 | 0.488 -> 0.648 | 0.243 -> 0.142 | 49% -> 38% | 1.40 -> 0.37 |
| Random Forest | Irregular | 0.392 -> 0.639 | +0.247 | 0.687 -> 0.838 | 0.362 -> 0.581 | 0.214 -> 0.115 | 35% -> 28% | 1.23 -> 0.32 |
| XGBoost | Pilot | 0.481 -> 0.669 | +0.188 | 0.681 -> 0.817 | 0.477 -> 0.614 | 0.224 -> 0.150 | 46% -> 31% | 0.91 -> 0.30 |
| XGBoost | Replicates 1-3 (mean) | 0.399 -> 0.649 | +0.250 | 0.620 -> 0.820 | 0.453 -> 0.620 | 0.267 -> 0.152 | 30% -> 27% | 1.11 -> 0.24 |
| XGBoost | Stress | 0.402 -> 0.587 | +0.185 | 0.637 -> 0.760 | 0.475 -> 0.351 | 0.218 -> 0.204 | 24% -> 2% | 0.50 -> 0.00 |
| XGBoost | Memoryless | 0.433 -> 0.694 | +0.261 | 0.663 -> 0.831 | 0.474 -> 0.639 | 0.286 -> 0.147 | 52% -> 39% | 1.59 -> 0.39 |
| XGBoost | Irregular | 0.326 -> 0.609 | +0.283 | 0.610 -> 0.838 | 0.340 -> 0.560 | 0.273 -> 0.120 | 40% -> 30% | 1.42 -> 0.28 |
| LSTM | Pilot | 0.412 -> 0.596 | +0.184 | 0.635 -> 0.737 | 0.406 -> 0.561 | 0.280 -> 0.171 | 33% -> 31% | 0.61 -> 0.52 |
| LSTM | Replicates 1-3 (mean) | 0.396 -> 0.547 | +0.151 | 0.602 -> 0.730 | 0.309 -> 0.517 | 0.289 -> 0.176 | 19% -> 22% | 0.62 -> 0.39 |
| LSTM | Stress | 0.371 -> 0.458 | +0.087 | 0.560 -> 0.680 | 0.380 -> 0.438 | 0.339 -> 0.197 | 29% -> 10% | 0.76 -> 0.43 |
| LSTM | Memoryless | 0.405 -> 0.622 | +0.217 | 0.602 -> 0.755 | 0.436 -> 0.596 | 0.386 -> 0.168 | 33% -> 33% | 1.08 -> 0.43 |
| LSTM | Irregular | 0.317 -> 0.517 | +0.200 | 0.624 -> 0.766 | 0.325 -> 0.519 | 0.255 -> 0.134 | 23% -> 32% | 0.67 -> 0.45 |

Variant B:

| Model | Data | AP (original -> new) | AP change | ROC-AUC | F1 | Brier | Warned >= 7 d early | False alerts / chiller-month |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Pilot | 0.454 -> 0.695 | +0.241 | 0.659 -> 0.814 | 0.472 -> 0.613 | 0.226 -> 0.148 | 33% -> 46% | 0.78 -> 0.49 |
| Random Forest | Replicates 1-3 (mean) | 0.419 -> 0.654 | +0.235 | 0.638 -> 0.811 | 0.460 -> 0.609 | 0.234 -> 0.151 | 23% -> 37% | 0.86 -> 0.38 |
| Random Forest | Stress | 0.404 -> 0.577 | +0.174 | 0.639 -> 0.762 | 0.485 -> 0.553 | 0.210 -> 0.175 | 24% -> 22% | 0.47 -> 0.32 |
| Random Forest | Memoryless | 0.435 -> 0.712 | +0.277 | 0.646 -> 0.830 | 0.483 -> 0.644 | 0.261 -> 0.144 | 48% -> 48% | 1.30 -> 0.46 |
| Random Forest | Irregular | 0.348 -> 0.635 | +0.287 | 0.659 -> 0.835 | 0.351 -> 0.581 | 0.216 -> 0.116 | 33% -> 37% | 0.90 -> 0.37 |
| XGBoost | Pilot | 0.413 -> 0.674 | +0.262 | 0.586 -> 0.812 | 0.450 -> 0.603 | 0.255 -> 0.152 | 33% -> 44% | 0.90 -> 0.57 |
| XGBoost | Replicates 1-3 (mean) | 0.349 -> 0.633 | +0.284 | 0.555 -> 0.808 | 0.435 -> 0.611 | 0.293 -> 0.155 | 20% -> 30% | 1.05 -> 0.44 |
| XGBoost | Stress | 0.358 -> 0.552 | +0.193 | 0.586 -> 0.748 | 0.458 -> 0.456 | 0.228 -> 0.189 | 12% -> 10% | 0.37 -> 0.16 |
| XGBoost | Memoryless | 0.382 -> 0.693 | +0.311 | 0.591 -> 0.824 | 0.461 -> 0.628 | 0.316 -> 0.149 | 52% -> 46% | 1.56 -> 0.57 |
| XGBoost | Irregular | 0.273 -> 0.603 | +0.329 | 0.551 -> 0.834 | 0.318 -> 0.555 | 0.276 -> 0.123 | 28% -> 28% | 1.08 -> 0.49 |
| LSTM | Pilot | 0.362 -> 0.587 | +0.225 | 0.571 -> 0.724 | 0.302 -> 0.546 | 0.296 -> 0.177 | 26% -> 36% | 0.64 -> 0.79 |
| LSTM | Replicates 1-3 (mean) | 0.364 -> 0.530 | +0.166 | 0.559 -> 0.704 | 0.269 -> 0.517 | 0.303 -> 0.179 | 17% -> 27% | 0.59 -> 0.43 |
| LSTM | Stress | 0.327 -> 0.437 | +0.110 | 0.529 -> 0.629 | 0.336 -> 0.404 | 0.346 -> 0.209 | 29% -> 20% | 0.77 -> 0.43 |
| LSTM | Memoryless | 0.384 -> 0.627 | +0.243 | 0.578 -> 0.746 | 0.423 -> 0.574 | 0.390 -> 0.169 | 28% -> 36% | 1.06 -> 0.61 |
| LSTM | Irregular | 0.280 -> 0.474 | +0.194 | 0.583 -> 0.716 | 0.260 -> 0.451 | 0.255 -> 0.145 | 12% -> 25% | 0.58 -> 0.68 |

### What the like-for-like comparison shows

* In all 30 comparisons (5 data groups, 3 models, 2 variants) the new model has higher AP and ROC-AUC and lower Brier. F1 is higher in 28; the two exceptions are XGBoost on the stress set. Part of the Brier gain is calibration.
* **The early-warning columns are not at equal alarm rates.** The original models keep the thresholds set on their one chiller and raise 0.37 to 1.59 false alerts per chiller-month in these rows, against 0.00 to 0.79 for the new ones (fewer in 28 of the 30). With more alarms an original model sometimes warns early more often (Random Forest variant A on the pilot: 49% at 0.81 against 38% at 0.34). No comparison at matched alarm rates was run.
* **Source of the gain (an inference, not isolated by a controlled run):** feature set, settings and cleaning each change results by little inside the Phase-2 pipeline (section 9), so most of it probably comes from the training data: 24 chillers and 245 fault events instead of one chiller and 8 episodes.

### 8.2 Original models on their own data (context only, not comparable with anything above)

Source: `models/frozen.json`, `outputs/metrics/test_results.csv`, `outputs/exp/metrics/x1_in_vs_out_of_sample.csv`. The Phase-2 models were **not** run on the original one-chiller data, so there is no comparison there.

| Model | Split of the original one-chiller data | AP | No-skill AP | ROC-AUC | Precision | Recall | F1 | Warned >= 7 d early | False alerts / month |
|---|---|---|---|---|---|---|---|---|---|
| Original RF | training | 0.998 | 0.379 | 0.999 | - | - | - | - | - |
| Original RF | validation | 0.814 | 0.488 | 0.816 | 0.897 | 0.436 | 0.587 | 2 of 3 | 0.28 |
| Original RF | test | 0.562 | 0.464 | 0.621 | 0.572 | 0.308 | 0.401 | 0 of 3 | 0.84 |
| Original XGBoost | training | 0.993 | 0.379 | 0.997 | - | - | - | - | - |
| Original XGBoost | validation | 0.823 | 0.488 | 0.826 | 0.953 | 0.339 | 0.500 | 2 of 3 | 0.28 |
| Original XGBoost | test | 0.527 | 0.464 | 0.608 | 0.528 | 0.195 | 0.285 | 0 of 3 | 1.12 |
| Original LSTM | training | not computed | - | - | - | - | - | - | - |
| Original LSTM | validation | 0.818 | 0.488 | - | 0.817 | 0.681 | 0.743 | 2 of 3 | 0.00 |
| Original LSTM | test | 0.635 | 0.464 | - | 0.564 | 0.482 | 0.520 | 1 of 3 | 0.56 |

## 9. Experiment results

All development folds, 14 days, mean AP lift unless stated.

### 9.1 Feature sets (default settings)

Source: `outputs/exp/metrics/s1_featureset_bykind_A.csv`, `_B.csv`. Definitions: `feature_inventory.md`.

| Feature set | Features | A: RF | A: XGB | A: LR | B: RF | B: XGB | B: LR |
|---|---|---|---|---|---|---|---|
| F0_original70 | 70 | 0.371 | 0.356 | 0.310 | 0.368 | 0.341 | 0.311 |
| F1_raw | 9 | 0.279 | 0.280 | 0.276 | 0.284 | 0.281 | 0.284 |
| F2_physical | 23 | 0.280 | 0.289 | 0.283 | 0.284 | 0.288 | 0.286 |
| F3_historical | 53 | 0.366 | 0.350 | 0.310 | 0.362 | 0.340 | 0.312 |
| F4_residual | 25 | 0.358 | 0.340 | 0.297 | 0.359 | 0.336 | 0.300 |
| F5_no_capacity_ratio | 64 | 0.371 | 0.340 | 0.314 | 0.373 | 0.340 | 0.315 |
| F6_no_load | 58 | 0.376 | 0.343 | 0.314 | 0.377 | 0.345 | 0.314 |
| F7_reduced | 25 | 0.364 | 0.341 | 0.292 | 0.357 | 0.321 | 0.284 |
| F8_enhanced | 109 | 0.366 | 0.337 | 0.305 | 0.365 | 0.335 | 0.308 |
| F9_enhanced_no_load | 88 | 0.369 | 0.334 | 0.309 | 0.369 | 0.338 | 0.309 |

The registered rule chose the smallest set within 0.01 of the best mean: 53 features (`F3_historical`).

### 9.2 Hyperparameter search

Source: `outputs/exp/metrics/s2_search_A.csv`, `_B.csv`, `s2l_search_A.csv`, `_B.csv`.

| Variant | Model | Settings tried | Lift at default settings | Best lift | Worst lift | Selected settings |
|---|---|---|---|---|---|---|
| A | Random Forest | 18 | 0.366 | 0.371 | 0.356 | `{cw: false, depth: 10, leaf: 200, trees: 200}` |
| A | XGBoost | 24 | 0.350 | 0.353 | 0.324 | `{cw: true, depth: 2, lr: 0.1, mcw: 5, trees: 600}` |
| A | Logistic regression | 5 | 0.310 | 0.315 | 0.309 | `{C: 0.01, cw: false}` |
| A | LSTM | 6 | no default run | 0.290 | 0.251 | `{cw: true, dropout: 0.0, epochs: 12, lr: 0.003, units: 16, window_h: 24}` |
| B | Random Forest | 18 | 0.362 | 0.369 | 0.351 | `{cw: false, depth: 10, leaf: 200, trees: 200}` |
| B | XGBoost | 24 | 0.340 | 0.342 | 0.305 | `{cw: true, depth: 3, lr: 0.03, mcw: 5, trees: 600}` |
| B | Logistic regression | 5 | 0.312 | 0.317 | 0.311 | `{C: 0.01, cw: false}` |
| B | LSTM | 6 | no default run | 0.305 | 0.261 | `{cw: true, dropout: 0.0, epochs: 12, lr: 0.003, units: 16, window_h: 24}` |

LSTM configurations (9 raw sensor inputs):

| Window (h) | Units | Dropout | Lift, variant A | Lift, variant B |
|---|---|---|---|---|
| 24 | 16 | 0.0 | 0.290 | 0.305 |
| 48 | 16 | 0.0 | 0.286 | 0.297 |
| 72 | 32 | 0.3 | 0.279 | 0.286 |
| 72 | 16 | 0.0 | 0.278 | 0.299 |
| 48 | 32 | 0.0 | 0.266 | 0.261 |
| 48 | 32 | 0.3 | 0.251 | 0.269 |

### 9.3 Preprocessing (XGBoost, default settings, variant A)

Source: `outputs/exp/metrics/prep_downstream_xgb_A.csv`, `x5_cleaning_quality_development.csv`.

| Method | Stuck cells missed (of 3,969) | Spikes missed (of 1,432) | Genuine readings altered | XGB lift, selected 53 | XGB lift, original 70 | XGB lift, enhanced 109 |
|---|---|---|---|---|---|---|
| P0 | 977 | 30 | 283 | 0.350 | 0.356 | 0.337 |
| P1 | 664 | 36 | 307 | 0.347 | 0.343 | 0.342 |
| P2 | 664 | 36 | 307 | 0.343 | 0.347 | 0.346 |
| P3 | 664 | 36 | 307 | 0.343 | 0.347 | 0.342 |
| P4 | 664 | 36 | 307 | 0.343 | 0.347 | 0.342 |

### 9.4 Ensembles

Source: `outputs/exp/metrics/model_ensembles.csv`, `rule_ensemble_A.csv`, `rule_ensemble_B.csv`. Weights chosen on the other folds.

| Variant | Combination | AP of best member / model | AP combined | Change | Folds better |
|---|---|---|---|---|---|
| A | models: all4 | 0.675 | 0.681 | +0.006 | 4/4 |
| A | models: rf_xgb | 0.670 | 0.673 | +0.003 | 2/4 |
| A | models: rf_xgb_lr | 0.670 | 0.676 | +0.006 | 4/4 |
| A | models: xgb_lstm | 0.654 | 0.663 | +0.010 | 4/4 |
| B | models: all4 | 0.669 | 0.672 | +0.004 | 3/4 |
| B | models: rf_xgb | 0.665 | 0.664 | -0.000 | 2/4 |
| B | models: rf_xgb_lr | 0.665 | 0.667 | +0.002 | 3/4 |
| B | models: xgb_lstm | 0.642 | 0.653 | +0.010 | 4/4 |
| A | Logistic regression + vibration rule | 0.612 | 0.623 | +0.011 | 3/4 |
| A | LSTM + vibration rule | 0.587 | 0.597 | +0.010 | 3/4 |
| A | Random Forest + vibration rule | 0.667 | 0.672 | +0.005 | 4/4 |
| A | XGBoost + vibration rule | 0.649 | 0.655 | +0.006 | 3/4 |
| B | Logistic regression + vibration rule | 0.614 | 0.623 | +0.009 | 3/4 |
| B | LSTM + vibration rule | 0.602 | 0.606 | +0.004 | 3/4 |
| B | Random Forest + vibration rule | 0.665 | 0.669 | +0.005 | 3/4 |
| B | XGBoost + vibration rule | 0.638 | 0.645 | +0.007 | 3/4 |

### 9.5 Adding days since the last fault to Random Forest (diagnostic)

| Data | Variant | RF AP | RF + calendar AP | Change | Warned >= 7 d early | False alerts / chiller-month |
|---|---|---|---|---|---|---|
| Validation | A | 0.667 | 0.834 | +0.167 | 42% -> 45% | 0.47 -> 0.51 |
| Validation | B | 0.665 | 0.833 | +0.168 | 30% -> 45% | 0.43 -> 0.51 |
| Pilot | A | 0.701 | 0.829 | +0.128 | 38% -> 59% | 0.34 -> 0.37 |
| Pilot | B | 0.695 | 0.829 | +0.134 | 46% -> 49% | 0.49 -> 0.41 |
| Replicates 1-3 (mean) | A | 0.659 | 0.854 | +0.195 | 29% -> 41% | 0.26 -> 0.45 |
| Replicates 1-3 (mean) | B | 0.654 | 0.852 | +0.198 | 37% -> 43% | 0.38 -> 0.43 |
| Stress | A | 0.575 | 0.830 | +0.254 | 15% -> 39% | 0.19 -> 0.37 |
| Stress | B | 0.577 | 0.829 | +0.251 | 22% -> 29% | 0.32 -> 0.37 |
| Memoryless | A | 0.717 | 0.479 | -0.238 | 38% -> 48% | 0.37 -> 0.61 |
| Memoryless | B | 0.712 | 0.477 | -0.235 | 48% -> 43% | 0.46 -> 0.57 |
| Irregular | A | 0.639 | 0.237 | -0.402 | 28% -> 37% | 0.32 -> 1.11 |
| Irregular | B | 0.635 | 0.237 | -0.399 | 37% -> 40% | 0.37 -> 1.07 |

### 9.6 Training coverage

Source: `outputs/exp/metrics/coverage_A.csv`.

| Training coverage (variant A) | Lift | ROC-AUC | Fit seconds per fold |
|---|---|---|---|
| XGBoost, as selected (21 chillers) | 0.353 | 0.808 | 6 |
| XGBoost, all 24 chillers | 0.360 | 0.807 | 2 |
| LSTM, as selected (21 chillers, 50% of sequences) | 0.290 | 0.744 | 8 |
| LSTM, 21 chillers, all sequences | 0.272 | 0.732 | 13 |
| LSTM, all chillers, all sequences | 0.295 | 0.735 | 6 |

### 9.7 Calibration (validation folds)

Source: `outputs/exp/metrics/calib_*.csv`.

| Variant | Model | Brier, raw | Brier, sigmoid | Brier, isotonic | Brier, constant | Calibration error, raw -> sigmoid |
|---|---|---|---|---|---|---|
| A | RF + calendar (diagnostic) | 0.109 | 0.112 | 0.112 | 0.209 | 0.040 -> 0.052 |
| A | Logistic regression | 0.162 | 0.163 | 0.163 | 0.209 | 0.033 -> 0.037 |
| A | LSTM | 0.206 | 0.174 | 0.175 | 0.209 | 0.161 -> 0.051 |
| A | Random Forest | 0.154 | 0.153 | 0.153 | 0.209 | 0.043 -> 0.035 |
| A | XGBoost | 0.183 | 0.158 | 0.159 | 0.209 | 0.148 -> 0.053 |
| B | RF + calendar (diagnostic) | 0.110 | 0.112 | 0.112 | 0.209 | 0.042 -> 0.055 |
| B | Logistic regression | 0.163 | 0.163 | 0.163 | 0.209 | 0.035 -> 0.036 |
| B | LSTM | 0.203 | 0.175 | 0.176 | 0.209 | 0.160 -> 0.072 |
| B | Random Forest | 0.155 | 0.154 | 0.155 | 0.209 | 0.046 -> 0.044 |
| B | XGBoost | 0.180 | 0.159 | 0.160 | 0.209 | 0.135 -> 0.049 |

## 10. What improved, what had no effect, what reduced performance

Rule applied to every row, from per-fold lift: **improved** or **reduced** needs a mean change of at least 0.01 and the same direction in at least 3 of 4 folds; everything else is **no clear effect**. Seed-to-seed variation is up to 0.004 for Random Forest, 0.036 for XGBoost and 0.029 for the LSTM, so small changes for the last two should be read with that in mind. Sources: `outputs/exp/metrics/oof_development_*.csv` and the files of section 9.

**Improved performance** (11)

| Area | Change | Variant | Mean change | Folds better | Verdict |
|---|---|---|---|---|---|
| features | Random Forest: add history features (9 raw -> 53) | A | +0.087 | 4/4 | improved |
| features | XGBoost: add history features (9 raw -> 53) | A | +0.071 | 4/4 | improved |
| features | Logistic regression: add history features (9 raw -> 53) | A | +0.034 | 4/4 | improved |
| features | Random Forest: add history features (9 raw -> 53) | B | +0.078 | 4/4 | improved |
| features | XGBoost: add history features (9 raw -> 53) | B | +0.059 | 4/4 | improved |
| features | Logistic regression: add history features (9 raw -> 53) | B | +0.028 | 4/4 | improved |
| ensembles | model ensemble xgb_lstm vs best member | B | +0.010 | 4/4 | improved |
| ensembles | Logistic regression plus vibration rule | A | +0.011 | 3/4 | improved |
| schedule information | RF plus days since last fault, regular spacing | A | +0.167 | 4/4 | improved |
| schedule information | RF plus days since last fault, regular spacing | B | +0.168 | 4/4 | improved |
| load variant | LSTM: variant B instead of A | B vs A | +0.015 | 3/4 | improved |

**Reduced performance** (6)

| Area | Change | Variant | Mean change | Folds better | Verdict |
|---|---|---|---|---|---|
| features | XGBoost: add chiller-relative features (70 -> 109) | A | -0.019 | 0/4 | reduced |
| LSTM design | LSTM: 72 h window instead of 24 h, 16 units | A | -0.012 | 1/4 | reduced |
| LSTM design | LSTM: 32 units, 48 h window instead of 24 h, 16 units | A | -0.024 | 1/4 | reduced |
| LSTM design | LSTM: 32 units, 48 h window instead of 24 h, 16 units | B | -0.044 | 0/4 | reduced |
| training data | LSTM: all sequences instead of half | A | -0.018 | 1/4 | reduced |
| load variant | XGBoost: variant B instead of A | B vs A | -0.011 | 1/4 | reduced |

**No clear effect** (60)

| Area | Change | Variant | Mean change | Folds better | Verdict |
|---|---|---|---|---|---|
| features | Random Forest: add physical/residual features (9 -> 23) | A | +0.001 | 2/4 | no clear effect |
| features | Random Forest: selected 53 instead of original 70 | A | -0.005 | 0/4 | no clear effect |
| features | Random Forest: add chiller-relative features (70 -> 109) | A | -0.005 | 1/4 | no clear effect |
| features | Random Forest: remove capacity-ratio and load features (70 -> 58) | A | +0.005 | 2/4 | no clear effect |
| features | XGBoost: add physical/residual features (9 -> 23) | A | +0.009 | 3/4 | no clear effect |
| features | XGBoost: selected 53 instead of original 70 | A | -0.005 | 2/4 | no clear effect |
| features | XGBoost: remove capacity-ratio and load features (70 -> 58) | A | -0.013 | 2/4 | no clear effect |
| features | Logistic regression: add physical/residual features (9 -> 23) | A | +0.008 | 3/4 | no clear effect |
| features | Logistic regression: selected 53 instead of original 70 | A | -0.000 | 2/4 | no clear effect |
| features | Logistic regression: add chiller-relative features (70 -> 109) | A | -0.005 | 2/4 | no clear effect |
| features | Logistic regression: remove capacity-ratio and load features (70 -> 58) | A | +0.004 | 2/4 | no clear effect |
| hyperparameters | Random Forest: selected settings instead of default | A | +0.005 | 3/4 | no clear effect |
| class weighting | Random Forest: remove class weighting (same other settings) | A | +0.005 | 3/4 | no clear effect |
| hyperparameters | XGBoost: selected settings instead of default | A | +0.003 | 3/4 | no clear effect |
| class weighting | XGBoost: remove class weighting (same other settings) | A | -0.007 | 0/4 | no clear effect |
| hyperparameters | Logistic regression: selected settings instead of default | A | +0.005 | 3/4 | no clear effect |
| class weighting | Logistic regression: remove class weighting (same other settings) | A | +0.003 | 3/4 | no clear effect |
| LSTM design | LSTM: 48 h window instead of 24 h, 16 units | A | -0.004 | 1/4 | no clear effect |
| features | Random Forest: add physical/residual features (9 -> 23) | B | +0.000 | 2/4 | no clear effect |
| features | Random Forest: selected 53 instead of original 70 | B | -0.005 | 0/4 | no clear effect |
| features | Random Forest: add chiller-relative features (70 -> 109) | B | -0.003 | 1/4 | no clear effect |
| features | Random Forest: remove capacity-ratio and load features (70 -> 58) | B | +0.010 | 4/4 | no clear effect |
| features | XGBoost: add physical/residual features (9 -> 23) | B | +0.007 | 4/4 | no clear effect |
| features | XGBoost: selected 53 instead of original 70 | B | -0.001 | 3/4 | no clear effect |
| features | XGBoost: add chiller-relative features (70 -> 109) | B | -0.007 | 1/4 | no clear effect |
| features | XGBoost: remove capacity-ratio and load features (70 -> 58) | B | +0.004 | 2/4 | no clear effect |
| features | Logistic regression: add physical/residual features (9 -> 23) | B | +0.002 | 3/4 | no clear effect |
| features | Logistic regression: selected 53 instead of original 70 | B | +0.000 | 3/4 | no clear effect |
| features | Logistic regression: add chiller-relative features (70 -> 109) | B | -0.003 | 3/4 | no clear effect |
| features | Logistic regression: remove capacity-ratio and load features (70 -> 58) | B | +0.003 | 2/4 | no clear effect |
| hyperparameters | Random Forest: selected settings instead of default | B | +0.006 | 4/4 | no clear effect |
| class weighting | Random Forest: remove class weighting (same other settings) | B | +0.006 | 4/4 | no clear effect |
| hyperparameters | XGBoost: selected settings instead of default | B | +0.002 | 2/4 | no clear effect |
| class weighting | XGBoost: remove class weighting (same other settings) | B | -0.011 | 2/4 | no clear effect |
| hyperparameters | Logistic regression: selected settings instead of default | B | +0.006 | 3/4 | no clear effect |
| class weighting | Logistic regression: remove class weighting (same other settings) | B | +0.003 | 3/4 | no clear effect |
| LSTM design | LSTM: 48 h window instead of 24 h, 16 units | B | -0.008 | 1/4 | no clear effect |
| LSTM design | LSTM: 72 h window instead of 24 h, 16 units | B | -0.006 | 1/4 | no clear effect |
| training data | XGBoost: all 24 chillers instead of 21 | A | +0.007 | 2/4 | no clear effect |
| training data | LSTM: all chillers and all sequences | A | +0.005 | 2/4 | no clear effect |
| cleaning | XGBoost: cleaning method P1 instead of P0 | A | -0.003 | 1/4 | no clear effect |
| cleaning | XGBoost: cleaning method P2 instead of P0 | A | -0.008 | 2/4 | no clear effect |
| cleaning | XGBoost: cleaning method P3 instead of P0 | A | -0.008 | 2/4 | no clear effect |
| cleaning | XGBoost: cleaning method P4 instead of P0 | A | -0.008 | 2/4 | no clear effect |
| ensembles | model ensemble all4 vs best member | A | +0.006 | 4/4 | no clear effect |
| ensembles | model ensemble rf_xgb vs best member | A | +0.003 | 2/4 | no clear effect |
| ensembles | model ensemble rf_xgb_lr vs best member | A | +0.006 | 4/4 | no clear effect |
| ensembles | model ensemble xgb_lstm vs best member | A | +0.010 | 4/4 | no clear effect |
| ensembles | model ensemble all4 vs best member | B | +0.004 | 3/4 | no clear effect |
| ensembles | model ensemble rf_xgb vs best member | B | -0.000 | 2/4 | no clear effect |
| ensembles | model ensemble rf_xgb_lr vs best member | B | +0.002 | 3/4 | no clear effect |
| ensembles | LSTM plus vibration rule | A | +0.010 | 3/4 | no clear effect |
| ensembles | Random Forest plus vibration rule | A | +0.005 | 4/4 | no clear effect |
| ensembles | XGBoost plus vibration rule | A | +0.006 | 3/4 | no clear effect |
| ensembles | Logistic regression plus vibration rule | B | +0.009 | 3/4 | no clear effect |
| ensembles | LSTM plus vibration rule | B | +0.004 | 3/4 | no clear effect |
| ensembles | Random Forest plus vibration rule | B | +0.005 | 3/4 | no clear effect |
| ensembles | XGBoost plus vibration rule | B | +0.007 | 3/4 | no clear effect |
| load variant | Random Forest: variant B instead of A | B vs A | -0.002 | 2/4 | no clear effect |
| load variant | Logistic regression: variant B instead of A | B vs A | +0.002 | 2/4 | no clear effect |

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

| Model | Data | AP | Lift | ROC-AUC | F1 | Detected | Warned >= 7 d early | False alerts / chiller-month | Alert precision |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Validation | 0.667 | 0.371 | 0.808 | 0.624 | 81% | 42% | 0.47 | 56% |
| Random Forest | Pilot | 0.701 | 0.408 | 0.819 | 0.612 | 82% | 38% | 0.34 | 66% |
| Random Forest | Replicates 1-3 (mean) | 0.659 | 0.371 | 0.815 | 0.616 | 72% | 29% | 0.26 | 68% |
| XGBoost | Validation | 0.649 | 0.353 | 0.808 | 0.602 | 67% | 29% | 0.46 | 53% |
| XGBoost | Pilot | 0.669 | 0.376 | 0.817 | 0.614 | 77% | 31% | 0.30 | 64% |
| XGBoost | Replicates 1-3 (mean) | 0.649 | 0.361 | 0.820 | 0.620 | 65% | 27% | 0.24 | 68% |
| Logistic regression | Validation | 0.611 | 0.315 | 0.787 | 0.587 | 80% | 34% | 0.48 | 54% |
| Logistic regression | Pilot | 0.611 | 0.319 | 0.795 | 0.611 | 85% | 31% | 0.32 | 68% |
| Logistic regression | Replicates 1-3 (mean) | 0.583 | 0.295 | 0.790 | 0.588 | 68% | 21% | 0.33 | 60% |
| LSTM | Validation | 0.587 | 0.290 | 0.744 | 0.553 | 61% | 24% | 0.45 | 49% |
| LSTM | Pilot | 0.596 | 0.303 | 0.737 | 0.561 | 87% | 31% | 0.52 | 54% |
| LSTM | Replicates 1-3 (mean) | 0.547 | 0.259 | 0.730 | 0.517 | 65% | 22% | 0.39 | 52% |
| RF + calendar (diagnostic) | Validation | 0.834 | 0.538 | 0.912 | 0.726 | 95% | 45% | 0.51 | 57% |
| RF + calendar (diagnostic) | Pilot | 0.829 | 0.536 | 0.931 | 0.764 | 95% | 59% | 0.37 | 66% |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 0.854 | 0.566 | 0.926 | 0.752 | 95% | 41% | 0.45 | 60% |
| Rule: days since last fault | Validation | 0.775 | 0.479 | 0.885 | 0.653 | 79% | 33% | 0.38 | 58% |
| Rule: days since last fault | Pilot | 0.750 | 0.458 | 0.898 | 0.726 | 82% | 33% | 0.25 | 68% |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.770 | 0.482 | 0.884 | 0.678 | 78% | 37% | 0.32 | 61% |
| Rule: vibration | Validation | 0.475 | 0.178 | 0.634 | 0.439 | 52% | 15% | 0.50 | 42% |
| Rule: vibration | Pilot | 0.526 | 0.233 | 0.672 | 0.452 | 46% | 31% | 0.37 | 51% |
| Rule: vibration | Replicates 1-3 (mean) | 0.462 | 0.174 | 0.645 | 0.463 | 44% | 19% | 0.27 | 55% |

Variant B:

| Model | Data | AP | Lift | ROC-AUC | F1 | Detected | Warned >= 7 d early | False alerts / chiller-month | Alert precision |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Validation | 0.665 | 0.369 | 0.804 | 0.613 | 72% | 30% | 0.43 | 57% |
| Random Forest | Pilot | 0.695 | 0.403 | 0.814 | 0.613 | 90% | 46% | 0.49 | 57% |
| Random Forest | Replicates 1-3 (mean) | 0.654 | 0.366 | 0.811 | 0.609 | 79% | 37% | 0.38 | 62% |
| XGBoost | Validation | 0.638 | 0.342 | 0.801 | 0.600 | 65% | 26% | 0.46 | 51% |
| XGBoost | Pilot | 0.674 | 0.382 | 0.812 | 0.603 | 90% | 44% | 0.57 | 52% |
| XGBoost | Replicates 1-3 (mean) | 0.633 | 0.344 | 0.808 | 0.611 | 79% | 30% | 0.44 | 55% |
| Logistic regression | Validation | 0.613 | 0.317 | 0.785 | 0.589 | 78% | 39% | 0.52 | 53% |
| Logistic regression | Pilot | 0.612 | 0.319 | 0.794 | 0.607 | 90% | 31% | 0.34 | 67% |
| Logistic regression | Replicates 1-3 (mean) | 0.583 | 0.295 | 0.789 | 0.583 | 73% | 25% | 0.37 | 58% |
| LSTM | Validation | 0.602 | 0.305 | 0.753 | 0.546 | 66% | 27% | 0.52 | 51% |
| LSTM | Pilot | 0.587 | 0.294 | 0.724 | 0.546 | 92% | 36% | 0.79 | 47% |
| LSTM | Replicates 1-3 (mean) | 0.530 | 0.242 | 0.704 | 0.517 | 68% | 27% | 0.43 | 54% |
| RF + calendar (diagnostic) | Validation | 0.833 | 0.536 | 0.911 | 0.723 | 95% | 45% | 0.51 | 55% |
| RF + calendar (diagnostic) | Pilot | 0.829 | 0.536 | 0.931 | 0.760 | 95% | 49% | 0.41 | 62% |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 0.852 | 0.564 | 0.925 | 0.750 | 96% | 43% | 0.43 | 60% |
| Rule: days since last fault | Validation | 0.775 | 0.479 | 0.885 | 0.653 | 79% | 33% | 0.38 | 58% |
| Rule: days since last fault | Pilot | 0.750 | 0.458 | 0.898 | 0.726 | 82% | 33% | 0.25 | 68% |
| Rule: days since last fault | Replicates 1-3 (mean) | 0.770 | 0.482 | 0.884 | 0.678 | 78% | 37% | 0.32 | 61% |
| Rule: vibration | Validation | 0.475 | 0.178 | 0.634 | 0.439 | 52% | 15% | 0.50 | 42% |
| Rule: vibration | Pilot | 0.526 | 0.233 | 0.672 | 0.452 | 46% | 31% | 0.37 | 51% |
| Rule: vibration | Replicates 1-3 (mean) | 0.462 | 0.174 | 0.645 | 0.463 | 44% | 19% | 0.27 | 55% |

### 12.2 Irregular and near-random spacing

Variant A:

| Model | Data | AP | Lift | ROC-AUC | F1 | Detected | Warned >= 7 d early | False alerts / chiller-month | Alert precision |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Memoryless | 0.717 | 0.418 | 0.833 | 0.648 | 79% | 38% | 0.37 | 60% |
| Random Forest | Irregular | 0.639 | 0.439 | 0.838 | 0.581 | 82% | 28% | 0.32 | 57% |
| XGBoost | Memoryless | 0.694 | 0.395 | 0.831 | 0.639 | 79% | 39% | 0.39 | 60% |
| XGBoost | Irregular | 0.609 | 0.410 | 0.838 | 0.560 | 74% | 30% | 0.28 | 59% |
| Logistic regression | Memoryless | 0.632 | 0.333 | 0.809 | 0.620 | 82% | 28% | 0.41 | 58% |
| Logistic regression | Irregular | 0.531 | 0.331 | 0.811 | 0.531 | 84% | 26% | 0.45 | 47% |
| LSTM | Memoryless | 0.622 | 0.321 | 0.755 | 0.596 | 75% | 33% | 0.43 | 55% |
| LSTM | Irregular | 0.517 | 0.316 | 0.766 | 0.519 | 77% | 32% | 0.45 | 45% |
| RF + calendar (diagnostic) | Memoryless | 0.479 | 0.180 | 0.748 | 0.586 | 92% | 48% | 0.61 | 50% |
| RF + calendar (diagnostic) | Irregular | 0.237 | 0.037 | 0.634 | 0.421 | 93% | 37% | 1.11 | 29% |
| Rule: days since last fault | Memoryless | 0.464 | 0.165 | 0.685 | 0.479 | 54% | 20% | 0.54 | 40% |
| Rule: days since last fault | Irregular | 0.232 | 0.032 | 0.576 | 0.374 | 61% | 28% | 0.93 | 23% |
| Rule: vibration | Memoryless | 0.477 | 0.177 | 0.630 | 0.460 | 39% | 18% | 0.36 | 44% |
| Rule: vibration | Irregular | 0.382 | 0.182 | 0.647 | 0.335 | 44% | 16% | 0.33 | 39% |

Variant B:

| Model | Data | AP | Lift | ROC-AUC | F1 | Detected | Warned >= 7 d early | False alerts / chiller-month | Alert precision |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Memoryless | 0.712 | 0.414 | 0.830 | 0.644 | 85% | 48% | 0.46 | 58% |
| Random Forest | Irregular | 0.635 | 0.436 | 0.835 | 0.581 | 88% | 37% | 0.37 | 57% |
| XGBoost | Memoryless | 0.693 | 0.394 | 0.824 | 0.628 | 87% | 46% | 0.57 | 50% |
| XGBoost | Irregular | 0.603 | 0.403 | 0.834 | 0.555 | 89% | 28% | 0.49 | 46% |
| Logistic regression | Memoryless | 0.629 | 0.330 | 0.805 | 0.616 | 84% | 34% | 0.43 | 58% |
| Logistic regression | Irregular | 0.539 | 0.339 | 0.811 | 0.536 | 88% | 28% | 0.49 | 47% |
| LSTM | Memoryless | 0.627 | 0.326 | 0.746 | 0.574 | 85% | 36% | 0.61 | 50% |
| LSTM | Irregular | 0.474 | 0.273 | 0.716 | 0.451 | 77% | 25% | 0.68 | 37% |
| RF + calendar (diagnostic) | Memoryless | 0.477 | 0.178 | 0.747 | 0.581 | 89% | 43% | 0.57 | 50% |
| RF + calendar (diagnostic) | Irregular | 0.237 | 0.037 | 0.634 | 0.421 | 95% | 40% | 1.07 | 30% |
| Rule: days since last fault | Memoryless | 0.464 | 0.165 | 0.685 | 0.479 | 54% | 20% | 0.54 | 40% |
| Rule: days since last fault | Irregular | 0.232 | 0.032 | 0.576 | 0.374 | 61% | 28% | 0.93 | 23% |
| Rule: vibration | Memoryless | 0.477 | 0.177 | 0.630 | 0.460 | 39% | 18% | 0.36 | 44% |
| Rule: vibration | Irregular | 0.382 | 0.182 | 0.647 | 0.335 | 44% | 16% | 0.33 | 39% |

### 12.3 Stress: changed operating conditions (noise x1.6-2.2, +3 to +6 C, weaker faults, double corruption)

Variant A:

| Model | Data | AP | Lift | ROC-AUC | F1 | Detected | Warned >= 7 d early | False alerts / chiller-month | Alert precision |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Stress | 0.575 | 0.273 | 0.763 | 0.552 | 46% | 15% | 0.19 | 65% |
| XGBoost | Stress | 0.587 | 0.284 | 0.760 | 0.351 | 7% | 2% | 0.00 | 100% |
| Logistic regression | Stress | 0.504 | 0.202 | 0.744 | 0.280 | 12% | 0% | 0.10 | 45% |
| LSTM | Stress | 0.458 | 0.158 | 0.680 | 0.438 | 54% | 10% | 0.43 | 46% |
| RF + calendar (diagnostic) | Stress | 0.830 | 0.527 | 0.906 | 0.715 | 85% | 39% | 0.37 | 65% |
| Rule: days since last fault | Stress | 0.783 | 0.480 | 0.883 | 0.675 | 73% | 46% | 0.29 | 62% |
| Rule: vibration | Stress | 0.414 | 0.112 | 0.629 | 0.473 | 51% | 29% | 0.50 | 45% |

Variant B:

| Model | Data | AP | Lift | ROC-AUC | F1 | Detected | Warned >= 7 d early | False alerts / chiller-month | Alert precision |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | Stress | 0.577 | 0.275 | 0.762 | 0.553 | 61% | 22% | 0.32 | 60% |
| XGBoost | Stress | 0.552 | 0.249 | 0.748 | 0.456 | 29% | 10% | 0.16 | 62% |
| Logistic regression | Stress | 0.510 | 0.208 | 0.744 | 0.282 | 15% | 0% | 0.08 | 55% |
| LSTM | Stress | 0.437 | 0.137 | 0.629 | 0.404 | 49% | 20% | 0.43 | 46% |
| RF + calendar (diagnostic) | Stress | 0.829 | 0.526 | 0.905 | 0.709 | 88% | 29% | 0.37 | 62% |
| Rule: days since last fault | Stress | 0.783 | 0.480 | 0.883 | 0.675 | 73% | 46% | 0.29 | 62% |
| Rule: vibration | Stress | 0.414 | 0.112 | 0.629 | 0.473 | 51% | 29% | 0.50 | 45% |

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

| Model | Data | Fault events | Detected | Warned >= 7 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 98% | 61% | 61% | 0.59 | 57% | 694 |
| Random Forest | Validation | 119 | 98% | 40% | 40% | 0.97 | 42% | 328 |
| Random Forest | Pilot | 39 | 92% | 54% | 54% | 0.85 | 48% | 102 |
| Random Forest | Replicates 1-3 (mean) | 237 | 88% | 41% | 41% | 0.55 | 57% | 518 |
| Random Forest | Stress | 41 | 73% | 41% | 41% | 0.55 | 55% | 82 |
| Random Forest | Memoryless | 61 | 89% | 52% | 52% | 0.62 | 52% | 133 |
| Random Forest | Irregular | 57 | 95% | 46% | 46% | 0.68 | 45% | 161 |
| XGBoost | Training | 292 | 96% | 51% | 51% | 0.78 | 47% | 718 |
| XGBoost | Validation | 119 | 85% | 46% | 46% | 0.90 | 42% | 316 |
| XGBoost | Pilot | 39 | 97% | 41% | 41% | 1.00 | 40% | 104 |
| XGBoost | Replicates 1-3 (mean) | 237 | 96% | 40% | 40% | 0.80 | 44% | 571 |
| XGBoost | Stress | 41 | 41% | 15% | 15% | 0.18 | 65% | 37 |
| XGBoost | Memoryless | 61 | 98% | 52% | 52% | 0.89 | 43% | 155 |
| XGBoost | Irregular | 57 | 98% | 33% | 33% | 0.96 | 33% | 185 |
| Logistic regression | Training | 292 | 98% | 46% | 46% | 0.90 | 48% | 826 |
| Logistic regression | Validation | 119 | 94% | 43% | 43% | 0.96 | 45% | 344 |
| Logistic regression | Pilot | 39 | 97% | 38% | 38% | 0.61 | 60% | 95 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 89% | 37% | 37% | 0.77 | 51% | 633 |
| Logistic regression | Stress | 41 | 37% | 5% | 5% | 0.29 | 50% | 42 |
| Logistic regression | Memoryless | 61 | 95% | 52% | 52% | 0.92 | 48% | 173 |
| Logistic regression | Irregular | 57 | 91% | 49% | 49% | 0.84 | 41% | 191 |
| LSTM | Training | 292 | 94% | 40% | 40% | 0.83 | 47% | 763 |
| LSTM | Validation | 119 | 83% | 34% | 34% | 0.95 | 41% | 321 |
| LSTM | Pilot | 39 | 95% | 49% | 49% | 0.95 | 45% | 111 |
| LSTM | Replicates 1-3 (mean) | 237 | 81% | 38% | 38% | 0.68 | 48% | 523 |
| LSTM | Stress | 41 | 66% | 32% | 32% | 0.79 | 40% | 89 |
| LSTM | Memoryless | 61 | 84% | 46% | 46% | 0.82 | 44% | 144 |
| LSTM | Irregular | 57 | 95% | 40% | 40% | 0.88 | 36% | 180 |
| RF + calendar (diagnostic) | Training | 292 | 100% | 49% | 49% | 0.95 | 42% | 777 |
| RF + calendar (diagnostic) | Validation | 119 | 100% | 64% | 64% | 1.00 | 42% | 327 |
| RF + calendar (diagnostic) | Pilot | 39 | 100% | 56% | 56% | 0.95 | 42% | 103 |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 237 | 100% | 57% | 57% | 1.05 | 39% | 667 |
| RF + calendar (diagnostic) | Stress | 41 | 100% | 59% | 59% | 1.06 | 41% | 115 |
| RF + calendar (diagnostic) | Memoryless | 61 | 100% | 44% | 44% | 1.07 | 39% | 170 |
| RF + calendar (diagnostic) | Irregular | 57 | 98% | 56% | 56% | 1.32 | 26% | 235 |
| Rule: days since last fault | Training | 292 | 100% | 54% | 54% | 0.71 | 48% | 642 |
| Rule: days since last fault | Validation | 119 | 100% | 45% | 45% | 0.72 | 47% | 266 |
| Rule: days since last fault | Pilot | 39 | 100% | 38% | 38% | 0.85 | 44% | 95 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 100% | 50% | 50% | 0.82 | 44% | 569 |
| Rule: days since last fault | Stress | 41 | 100% | 56% | 56% | 0.79 | 46% | 92 |
| Rule: days since last fault | Memoryless | 61 | 80% | 31% | 31% | 0.89 | 37% | 138 |
| Rule: days since last fault | Irregular | 57 | 95% | 42% | 42% | 1.24 | 26% | 219 |
| Rule: vibration | Training | 292 | 74% | 34% | 34% | 0.91 | 36% | 681 |
| Rule: vibration | Validation | 119 | 71% | 34% | 34% | 0.98 | 33% | 290 |
| Rule: vibration | Pilot | 39 | 77% | 49% | 49% | 0.98 | 38% | 103 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 69% | 30% | 30% | 0.83 | 36% | 511 |
| Rule: vibration | Stress | 41 | 83% | 46% | 46% | 1.09 | 35% | 109 |
| Rule: vibration | Memoryless | 61 | 80% | 36% | 36% | 1.03 | 34% | 152 |
| Rule: vibration | Irregular | 57 | 75% | 28% | 28% | 0.96 | 27% | 175 |
| Rule: vibration_z | Training | 292 | 74% | 40% | 40% | 1.06 | 33% | 775 |
| Rule: vibration_z | Validation | 119 | 77% | 42% | 42% | 0.99 | 37% | 313 |
| Rule: vibration_z | Pilot | 39 | 74% | 41% | 41% | 0.91 | 38% | 99 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 77% | 40% | 40% | 1.01 | 35% | 609 |
| Rule: vibration_z | Stress | 41 | 78% | 49% | 49% | 0.92 | 38% | 97 |
| Rule: vibration_z | Memoryless | 61 | 75% | 31% | 31% | 0.97 | 36% | 144 |
| Rule: vibration_z | Irregular | 57 | 86% | 39% | 39% | 1.47 | 22% | 251 |

Variant B:

| Model | Data | Fault events | Detected | Warned >= 7 d early (plan) | Warned >= 7 d early | False alerts / chiller-month | Alert precision | Alerts |
|---|---|---|---|---|---|---|---|---|
| Random Forest | Training | 292 | 99% | 67% | 67% | 0.70 | 51% | 729 |
| Random Forest | Validation | 119 | 95% | 40% | 40% | 0.98 | 40% | 320 |
| Random Forest | Pilot | 39 | 95% | 49% | 49% | 0.91 | 44% | 103 |
| Random Forest | Replicates 1-3 (mean) | 237 | 95% | 47% | 47% | 0.83 | 46% | 619 |
| Random Forest | Stress | 41 | 88% | 51% | 51% | 0.93 | 47% | 115 |
| Random Forest | Memoryless | 61 | 93% | 57% | 57% | 0.87 | 44% | 158 |
| Random Forest | Irregular | 57 | 98% | 46% | 46% | 0.88 | 36% | 181 |
| XGBoost | Training | 292 | 99% | 54% | 54% | 0.92 | 43% | 798 |
| XGBoost | Validation | 119 | 95% | 44% | 44% | 0.99 | 40% | 333 |
| XGBoost | Pilot | 39 | 97% | 51% | 51% | 1.13 | 39% | 116 |
| XGBoost | Replicates 1-3 (mean) | 237 | 98% | 48% | 48% | 0.96 | 42% | 660 |
| XGBoost | Stress | 41 | 68% | 20% | 20% | 0.64 | 43% | 76 |
| XGBoost | Memoryless | 61 | 98% | 54% | 54% | 1.02 | 39% | 169 |
| XGBoost | Irregular | 57 | 100% | 40% | 40% | 1.15 | 29% | 211 |
| Logistic regression | Training | 292 | 96% | 48% | 48% | 0.80 | 54% | 853 |
| Logistic regression | Validation | 119 | 93% | 47% | 47% | 0.91 | 47% | 341 |
| Logistic regression | Pilot | 39 | 95% | 41% | 41% | 0.63 | 60% | 98 |
| Logistic regression | Replicates 1-3 (mean) | 237 | 86% | 36% | 36% | 0.70 | 53% | 591 |
| Logistic regression | Stress | 41 | 37% | 5% | 5% | 0.27 | 51% | 43 |
| Logistic regression | Memoryless | 61 | 95% | 49% | 49% | 0.84 | 49% | 162 |
| Logistic regression | Irregular | 57 | 91% | 53% | 53% | 0.78 | 42% | 186 |
| LSTM | Training | 292 | 98% | 48% | 48% | 0.98 | 42% | 827 |
| LSTM | Validation | 119 | 88% | 35% | 35% | 1.00 | 40% | 334 |
| LSTM | Pilot | 39 | 100% | 36% | 36% | 1.39 | 34% | 134 |
| LSTM | Replicates 1-3 (mean) | 237 | 90% | 38% | 38% | 0.83 | 44% | 601 |
| LSTM | Stress | 41 | 76% | 15% | 15% | 0.87 | 38% | 95 |
| LSTM | Memoryless | 61 | 98% | 48% | 48% | 1.12 | 38% | 178 |
| LSTM | Irregular | 57 | 93% | 39% | 39% | 1.11 | 31% | 217 |
| RF + calendar (diagnostic) | Training | 292 | 100% | 48% | 48% | 0.93 | 42% | 758 |
| RF + calendar (diagnostic) | Validation | 119 | 100% | 60% | 60% | 0.93 | 42% | 307 |
| RF + calendar (diagnostic) | Pilot | 39 | 100% | 54% | 54% | 1.01 | 41% | 108 |
| RF + calendar (diagnostic) | Replicates 1-3 (mean) | 237 | 100% | 61% | 61% | 1.10 | 38% | 691 |
| RF + calendar (diagnostic) | Stress | 41 | 100% | 56% | 56% | 1.09 | 41% | 118 |
| RF + calendar (diagnostic) | Memoryless | 61 | 98% | 46% | 46% | 1.11 | 38% | 170 |
| RF + calendar (diagnostic) | Irregular | 57 | 98% | 54% | 54% | 1.36 | 25% | 236 |
| Rule: days since last fault | Training | 292 | 100% | 54% | 54% | 0.71 | 48% | 642 |
| Rule: days since last fault | Validation | 119 | 100% | 45% | 45% | 0.72 | 47% | 266 |
| Rule: days since last fault | Pilot | 39 | 100% | 38% | 38% | 0.85 | 44% | 95 |
| Rule: days since last fault | Replicates 1-3 (mean) | 237 | 100% | 50% | 50% | 0.82 | 44% | 569 |
| Rule: days since last fault | Stress | 41 | 100% | 56% | 56% | 0.79 | 46% | 92 |
| Rule: days since last fault | Memoryless | 61 | 80% | 31% | 31% | 0.89 | 37% | 138 |
| Rule: days since last fault | Irregular | 57 | 95% | 42% | 42% | 1.24 | 26% | 219 |
| Rule: vibration | Training | 292 | 74% | 34% | 34% | 0.91 | 36% | 681 |
| Rule: vibration | Validation | 119 | 71% | 34% | 34% | 0.98 | 33% | 290 |
| Rule: vibration | Pilot | 39 | 77% | 49% | 49% | 0.98 | 38% | 103 |
| Rule: vibration | Replicates 1-3 (mean) | 237 | 69% | 30% | 30% | 0.83 | 36% | 511 |
| Rule: vibration | Stress | 41 | 83% | 46% | 46% | 1.09 | 35% | 109 |
| Rule: vibration | Memoryless | 61 | 80% | 36% | 36% | 1.03 | 34% | 152 |
| Rule: vibration | Irregular | 57 | 75% | 28% | 28% | 0.96 | 27% | 175 |
| Rule: vibration_z | Training | 292 | 74% | 40% | 40% | 1.06 | 33% | 775 |
| Rule: vibration_z | Validation | 119 | 77% | 42% | 42% | 0.99 | 37% | 313 |
| Rule: vibration_z | Pilot | 39 | 74% | 41% | 41% | 0.91 | 38% | 99 |
| Rule: vibration_z | Replicates 1-3 (mean) | 237 | 77% | 40% | 40% | 1.01 | 35% | 609 |
| Rule: vibration_z | Stress | 41 | 78% | 49% | 49% | 0.92 | 38% | 97 |
| Rule: vibration_z | Memoryless | 61 | 75% | 31% | 31% | 0.97 | 36% | 144 |
| Rule: vibration_z | Irregular | 57 | 86% | 39% | 39% | 1.47 | 22% | 251 |
