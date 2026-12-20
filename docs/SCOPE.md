# HVAC Chiller Fault Prediction: Scope and Milestones

**Version:** 1.3 (G2 approved 2026-12-20)
**Last updated:** 2026-12-20

## 0. How to use this document

- **Precedence:** the assignment (`ML_assignement_v2.docx`), then this file, then chat discussion.
- This file says **what** is built and **when it counts as done**. `docs/project_context.md` records **what happened** (assumptions, results, open questions).
- Tick a box only when the item has been run and checked.
- A scope change needs a row in the change log (section 10) before the work starts.
- **Gates** are hard stops. No work past a gate without explicit approval.
- **Tiers:** **[M]** required by the assignment, or needed to make a required result trustworthy. **[S]** committed in the project brief, beyond the assignment. **[C]** optional.

## 1. Objective

At each 15-minute timestamp `t`, using only information available at `t`, score the chance that a **new** fault begins within the next 14 days. Aim to warn at least 7 days ahead for as many fault episodes as possible, at a tolerable false alert rate.

The work is judged on sound time-series practice, honest results and the ability to explain every choice. Accuracy alone is not a goal.

## 2. Decisions

| ID | Question | Decision | Status |
|----|----------|----------|--------|
| D1 | Dataset length | 18 months: 2026-01-01 to 2027-06-30, 52,416 rows, about 14 fault episodes. Must include enough healthy operation, realistic degradation, recovery periods and fault coverage in every split | Approved |
| D2 | Copy the 8 sample rows? | No. Use them to calibrate, document why, keep degradation over days or weeks | Approved |
| D3 | Python version | 3.12 (local 3.12.10), subject to compatibility | Approved, verified 2026-12-20 |
| D4 | Alert rules | As in section 5. Primary objective 0.5 false alerts per month on validation; also report the trade-off at 1. Objectives, not acceptance requirements: report actual results if neither is met | Approved |
| D5 | Commitment | Random Forest, XGBoost and LSTM are committed. Optional items may be simplified | Approved |

**Why D1.** Six months is not enough with a 14-day horizon:

| | 6 months, 8 faults | 18 months, 14 faults |
|---|---|---|
| Share labelled "fault within 14 days" | about 62% (estimate) | 37 to 44% of scored rows (from the schedule) |
| Scored days in a 20% test split, after removing the last 14 | about 22 | about 95 |
| Fault onsets expected in test | 1 to 2 | about 3 |
| Seasons seen in training | about 3.5 months | about 11 months |

At 62% positives, a model that always alerts looks good. Even at 18 months, 3 test events is a small sample: each one moves the detection rate by about 33 points. State this in the report.

**Why D2.** In the sample, the fault appears after under 2 hours of drift, which contradicts "drift gradually in the days or weeks before each fault". It would also have almost no history to predict from.

**D3 result.** Smoke tests pass on 3.12.10. scikit-learn is pinned to 1.8.0 because Windows Smart App Control blocked a file in 1.10.0.

The load definition, climate and meaning of `Fault = 1` are set out in [data_generation_spec.md](data_generation_spec.md) for Gate G1.

## 3. In and out of scope

**In:** synthetic data generation, data quality and cleaning, exploratory analysis, causal feature engineering, Random Forest, XGBoost, compact LSTM, event-level evaluation, interpretability, robustness test on a second synthetic set, tests, report, walkthrough notes.

**Out:** frontend, API, database, cloud, real-time deployment, fault-type classification, root-cause diagnosis, Remaining Useful Life, Temporal Fusion Transformer, any claim of real-world reliability.

**Constraint:** the assignment forbids sharing it or the dataset outside the selection process. No public repository.

## 4. Fixed technical rules

1. **Label:** `y(t) = 1` if a fault onset falls in `(t, t + 14 days]`.
2. **Onset:** first `Fault = 1` row of an independent episode. Episodes less than 24 h apart are merged.
3. Rows with an active fault are excluded from training and supervised metrics.
4. Rows whose 14-day outcome cannot be established are excluded. Unknown is never turned into normal.
5. **Split:** chronological, 60/20/20 proposed, boundaries fixed at Gate 1 from dates and event coverage only.
6. **Purging:** a label window may not cross into the next partition. Features may look back across a boundary, because the past is available in real use.
7. Each validation and test onset sits at least 14 days after its partition starts, and every onset at least 14 days before its partition ends.
8. No backward fill, centred windows or future values. Imputers, scalers, baselines and selectors are fitted on training data only.
9. `Fault`, the hidden degradation variable and event metadata are never model features.
10. No detailed test-period analysis until Gate 3. The simulator's event schedule is not used to design features.
11. One seed per run, with independent child generators spawned from it and passed to functions. No function re-seeds. Seeds: data 42, model 42, robustness 100.
12. A model score is called a probability only with a calibration check beside it.

## 5. Evaluation definitions

**Alerts (D4)**
- An alert opens after the score stays at or above the threshold for `K` consecutive samples (`K` chosen on validation).
- It closes after 24 h below the threshold, and expires after 14 days. A still-high score then raises a new notification.

**Events**
- An alert is **true** if a fault onset follows within 14 days of its start. Otherwise it is **false**.
- **Lead time** = onset minus start of the true alert.
- An alert in the last 14 days of a split with no onset after it is **undetermined** and counts as neither.
- Each fault is **early** (lead at least 7 days), **late** (under 7 days) or **missed**.

**Threshold selection (validation only):** most faults detected early within 0.5 false alerts per month; ties broken by F1. The result at 1 per month is reported beside it.

**Reported for each model:** precision, recall, F1, average precision (with the positive share as the no-skill line), confusion matrix, fault detection rate, share detected early, mean and median lead time, false positive rate, false alerts per month, share of time in alert, training time, prediction time.

**Comparators**, on the same timestamps as the models:
- always alert;
- a no-skill notifier that re-alerts on a fixed period;
- single thresholds on 24 h vibration, supply-air temperature and output per load (threshold chosen on validation).

Models are not required to beat them; the comparison is reported as measured.

**Per fault type:** report detected and early as counts (for example 1 of 1). Say how small each sample is.

## 6. Status

| Milestone | Stage | Gate after | Status |
|-----------|-------|------------|--------|
| M0 Setup and scope | | | Done |
| M1 Data specification | 1 | **G1** | Done |
| M2 Data generation | 2 | | Done |
| M3 Cleaning and EDA | 3 | **G2** | Done (G2 approved) |
| M4 Features, target, split | 4, 5 | | Done |
| M5 Modeling | 6 | **G3** | Done (G3 verified) |
| M6 Evaluation and interpretability | 7 | | Done |
| M7 Robustness test | 8 | | Done |
| M8 Report and delivery | | | Awaiting approval |

Status values: Not started, In progress, Awaiting approval, Done.

## 7. Milestones

### M0: Setup and scope
- [x] [M] Decisions D1 to D5 confirmed; this file set to 1.0
- [x] [M] Virtual environment, `requirements.txt` with installed versions
- [x] [M] Folder structure (section 8)
- [x] [M] `docs/project_context.md` and `docs/ai_usage_note.md` started

**Done when:** all libraries import in the new environment.

### M1: Data generation specification
- [x] [M] Sensor relationships and formulas, each marked **physical** or **assumed**
- [x] [M] Healthy ranges, daily and seasonal patterns, noise
- [x] [M] Degradation (mechanical, heat transfer, cooling), severity, duration, recovery
- [x] [M] Non-fault disturbances, with overlap between healthy and degraded readings
- [x] [M] Corruption plan and rates
- [x] [M] Event schedule and proposed split boundaries
- [x] [M] `docs/data_generation_spec.md` and `docs/data_generation_prompt.md`

**Done when:** you can explain how each sensor is produced.
**Gate G1:** approve the specification before the full dataset is generated.
**Be ready to answer:** Which relationships are physics and which are your choices? Why can't one threshold predict every fault?

### M2: Data generation and validation
- [x] [M] `src/generate_data.py`, `config/generation_config.json`
- [x] [M] One continuous series; scenarios are functions within one pipeline
- [x] [M] Raw CSV, event metadata, corruption log
- [x] [M] Checks: timestamps, rows, schema, distributions, fault count, `Fault = 1` share of 1 to 5%, degradation, recovery
- [x] [M] Tests: same seed gives same output, another seed differs, schema, event count, labels

**Done when:** tests pass and the raw file is saved and never modified again.

### M3: Cleaning and exploratory analysis
- [x] [M] `src/preprocessing.py`: missing values, duplicates, types, invalid values, gaps, outliers, frozen sensors, noise
- [x] [M] Real equipment abnormalities are not removed as outliers
- [x] [M] Data quality report with before/after figures and reasons
- [x] [M] Plots: distributions, correlations, daily/seasonal patterns, trends, class imbalance, each with a short observation
- [x] [S] Plots: missingness, cleaning before/after, power vs load, COP and vibration, fault timelines, healthy vs degrading, temporary vs sustained, pre-fault paths, recovery
- [x] [S] Five analytical scenario subsets (not training partitions)
- [x] [M] Critical review: unrealistic relations, too-easy faults, event coverage, leakage
- [x] [M] `notebooks/01_data_exploration.ipynb`

**G2 corrective actions (first submission not fully approved, 2026-12-20)**
- [x] [M] Data version v2: dips in fault-free periods; v1 preserved and reproducible
- [x] [M] Output-per-load dependency explained; threshold rule kept as baseline
- [x] [M] Cooling separability explained with overlap and event counts
- [x] [M] Cleaning false positives traced; two-tier rules with indicator columns
- [x] [M] Dataset re-validated; tests updated and added
- [x] [M] Local Git repository, no remote, data versions identified
- [x] [M] Updated [G2_review.md](G2_review.md)

**Done when:** every cleaning step has a written reason.
**Gate G2:** approve data quality and realism before features or models. **Passed 2026-12-20**: keep data v2 including set-point changes; accept the documented limitations.
**Be ready to answer:** Why this fill method? How did you tell a sensor error from a real fault signal?

### M4: Features, target and split
- [x] [M] `src/features.py`: physical, lag, rolling, rate of change, calendar
- [x] [S] Trend slopes, short/long ratios, abnormality duration, variability change; 40 to 70 features in total
- [x] [C] Residuals from a normal-operation baseline fitted on training data
- [x] [M] Feature groups tagged for the ablation in M6 (capacity ratios; load and its derivatives)
- [x] [M] Feature table with formula, meaning, expected value, limitation
- [x] [M] Target and split per section 4
- [x] [M] Tests: changing future values leaves past features unchanged; split order; label windows; no metadata columns
- [x] [M] `notebooks/02_feature_engineering.ipynb`

**Done when:** leakage tests pass and event counts per split are recorded.
**Be ready to answer:** Why 14 days? Why purge? Why is the positive share so different from the `Fault` share?

### M5: Modeling
- [x] [M] Trivial baselines (section 5)
- [x] [M] Random Forest with controlled depth
- [x] [M] XGBoost with regularization, small search, early stopping on validation
- [x] [M] Class weighting tested and justified either way
- [x] [S] LSTM: 192 steps, training-fitted scaling, one small layer, dropout, early stopping, no sequence across a large gap
- [x] [S] Test: each LSTM target matches the last timestamp of its sequence
- [x] [M] Thresholds and alert settings chosen on validation
- [x] [M] `src/train_models.py`, saved models, `notebooks/03_model_training.ipynb`

**Done when:** models and thresholds are saved and listed in `project_context.md`.
**Gate G3 (added to the brief):** confirm the model freeze before the test period is scored. Pre-authorised by the user on 2026-12-20, on condition that all verification checks pass and are recorded in `docs/G3_verification.md`.
**Be ready to answer:** How does boosting differ from bagging? What does the LSTM see that the trees do not?

### M6: Evaluation and interpretability
- [x] [M] `src/evaluation.py`; all section 5 metrics; comparison table
- [x] [M] Precision-recall curves and confusion matrices
- [x] [M] Test prediction CSV: timestamp, label if known, score, model, alert status, for every test timestamp
- [x] [M] Test for prediction output format
- [x] [S] XGBoost SHAP summary and one explained prediction; Random Forest importance; LSTM loss curves
- [x] [M] Ablation: (a) all features; (b) without `Output_per_load`, `Cooling_Output_Estimate` and derivatives; (c) also without `Chiller_Load_%` and derivatives. Same timestamps; thresholds chosen on validation
- [ ] [C] Probability calibration (checked, not recalibrated); other ablations; walk-forward backtest. Deferred
- [x] [M] `notebooks/04_model_evaluation.ipynb`

**Done when:** results come from one run of frozen models, reported as measured.
**Be ready to answer:** Why this threshold? Which faults were missed or late, and why? Why is SHAP not proof of cause?

### M7: Robustness test
- [x] [S] 90-day set with seed 100 and new fault dates, durations, speeds, noise, gaps and disturbances
- [x] [S] Same fitted pipeline, models and thresholds; no refitting
- [x] [S] Comparison with test results, with likely reasons for differences

**Done when:** the comparison is written, including that it shows nothing about real chillers.

### M8: Report and delivery
- [x] [M] Report, 2 pages maximum: approach, assumptions, results, recommendations, limits of synthetic data
- [x] [M] README with setup and versions
- [ ] [M] AI usage note, including what **you** changed or corrected (draft written; awaiting your rewrite)
- [x] [S] Walkthrough notes, including how to change horizon, threshold and `K` live
- [x] [M] Clean run from a fresh environment reproduces the results

**Done when:** every [M] box in this file is ticked.

### Closing each milestone
Record in `project_context.md`: what was built, why, key concepts, assumptions, limitations, actual verification output and likely interview questions. Add any AI-output corrections to the AI usage note.

## 8. Project layout

```
config/      generation_config.json (v2)  generation_config_v1.json
data/        raw/<version>/  metadata/<version>/  processed/  scenarios/
notebooks/   01 to 04
src/         generate_data, preprocessing, features, train_models, evaluation
tests/
models/
outputs/     figures/  predictions/  metrics/
docs/        SCOPE, project_context, data_generation_spec, data_generation_prompt, ai_usage_note, report
README.md    requirements.txt
```

## 9. Risks and cut order

The assignment suggests 3 to 4 hours. The [M] plus [S] scope is much larger than that, mostly in the time needed to review and understand it.

**If time runs short, cut or simplify in this order:** all [C], then M7, then extra [S] plots and features. The LSTM stays (D5). Never cut leakage tests, the event-level evaluation or your own understanding.

| Risk | Response |
|------|----------|
| Faults too easy because we wrote the simulator | Overlap, disturbances, threshold baselines, review at G2 |
| Models close to chance on v2 | Report as measured. Do not tune the simulator after seeing model results |
| Few validation and test events | Report counts beside every rate; do not over-rank models |
| Threshold unstable on about 3 validation faults | Check sensitivity around the chosen value |
| Model learns the fault schedule | Irregular spacing; no absolute date features |

## 10. Change log

| Date | Version | Change |
|------|---------|--------|
| 2026-12-19 | 0.9 | First draft |
| 2026-12-20 | 1.0 | D1 to D3 approved (D3 changed to Python 3.12); D4, D5 taken as approved. Rule 11 refined to spawned generators. Added the undetermined-alert rule |
| 2026-12-20 | 1.1 | G1 passed. D4 set to 0.5 (primary) and 1 per month; D5 approved. Rule 7 extended. LSTM removed from the cut order. No-skill comparator added |
| 2026-12-20 | 1.2 | G2 corrective actions: data version v2 (fault-free dips, set-point changes); two-tier cleaning; supply-air and output-per-load baselines; feature ablation moved from [C] to [M]; per-type counts; local Git |
| 2026-12-20 | 1.3 | G2 approved. Data v2 frozen; no changes to the simulator from model results. Autonomous execution of M4 to M8 authorised, G3 pre-authorised after verification. Seed-100 configuration frozen before modelling (`config/generation_config_stress.json`). Known limitation: some validation and test readings were inspected while the cleaning rules were refined, so the test result is not fully untouched; seed 100 is the untouched check |
