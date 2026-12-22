# Phase 3: final Random Forest for HVAC chiller fault prediction

Predicts, for every 15-minute reading of a chiller, whether a fault will start within the next **14 days**, and raises an alert when the score stays high.
All data are synthetic. This folder holds the final model, the evidence behind it and everything needed to reproduce it. Phase 1 and Phase 2 files are untouched.

**Result in one paragraph.** The Random Forest keeps the settings frozen in Phase 2 (depth 10, minimum leaf 200, 200 trees). What changed is the information it sees: features that measure how each signal departs from the same chiller's own recent normal and how persistently it stays there (39 columns, `d_`). On the 24 development chillers (out-of-fold, about 0.5 false alerts per chiller-month) this raises average precision from .668 to .696 (variant A) and from .664 to .689 (variant B), faults detected from 81 % to 96 % and from 72 % to 89 %, and faults warned at least 7 days ahead from 42 % to 47 % and from 30 % to 39 % (seed 42); with the 7-day alert expiry the early-warning share is 53 % (A, five seeds, no spread) and 50 % ± 3 % (B). It does **not** reach the other Phase 3 targets (80 % alert precision, 80 % timestamp precision at 60 % recall). The final investigation (`docs/early_warning_diagnosis.md`) shows why: 41 % of faults carry almost no measurable change 14 days before onset, so the main limit on early warning is missing information in the simulated data, not the model, the labels or the feature set.

## Final numbers (development folds, alert settings chosen on three folds and applied to the fourth)

| | A original | A final, 14-day expiry | **A final, 7-day expiry** | B original | B final, 14-day expiry | **B final, 7-day expiry** |
|---|---|---|---|---|---|---|
| Average precision (no-skill .292) | .667 | .694 | **.694** | .665 | .689 | **.689** |
| AP, mean ± sd of 5 seeds | .668 ± .002 | .696 ± .002 | .696 ± .002 | .664 ± .001 | .689 ± .001 | .689 ± .001 |
| Faults detected (of 119) | 80.7 % | 95.8 % | 95.8 % | 72.3 % | 89.1 % | 88.2 % |
| Faults warned ≥ 7 days early (seed 42) | 42.0 % | 47.1 % | **52.9 %** | 30.3 % | 38.7 % | **47.1 %** |
| …mean ± sd of 5 seeds | 38.7 ± 2.7 % | 43.4 ± 2.2 % | **52.9 ± 0.0 %** | 31.8 ± 1.5 % | 39.0 ± 1.0 % | **49.6 ± 2.8 %** |
| Median warning time (days) | 7.3 | 6.3 | | 5.6 | 5.5 | |
| Alert precision | 55.9 % | 60.3 % | 65.1 % | 56.8 % | 57.4 % | 64.1 % |
| False alerts per chiller-month | 0.47 | 0.50 | 0.53 | 0.43 | 0.50 | 0.49 |
| Share of time in alert | 20.8 % | 24.3 % | 24.0 % | 18.7 % | 23.1 % | 23.4 % |
| Timestamp recall at 80 % precision (best case) | 25.7 % | 33.8 % | 33.8 % | 23.7 % | 30.2 % | 30.2 % |

The final model is the forest with the 39 degradation features and a **7-day alert expiry**: an alert that stays high after 7 days notifies again (the earlier rule waited 14 days). A longer expiry lets an alert raised too early (over 14 days ahead, which counts as false) hide a later alert that would have been a correct 7–14-day warning. The rule changes only the alerts, not the scores, so AP is identical in both columns. It sends more notifications (309 against 254 alerts over the development set in A).

Paired bootstrap over the 24 chillers (2000 resamples): AP gain +.027, 95 % interval [.009, .064] (A) and [.007, .064] (B). The gain in faults warned early (+5 and +8 points) is larger than the seed-to-seed variation but its chiller-level interval includes zero ([−.02, .12] and [−.02, .18]); treat it as suggestive. The detection gain is clear (interval [.93, .99] against [.75, .86] for A). Full tables: `outputs/report/final_comparison.csv`, `final_families.csv`, `final_lead_distribution.csv`, `final_chillers.csv`, `final_seeds.csv`.

## Where things are

| What | Where |
|---|---|
| Technical report (two pages) | `docs/technical_report.md`, `docs/technical_report.pdf` |
| Why early warning is limited: diagnosis, precursor tables, horizon and label tests | `docs/early_warning_diagnosis.md`, `outputs/precursors/`, `outputs/p30/`, `outputs/p16/seeds_{A,B}.csv` |
| Fault-pattern analysis (30/21/14/7 days before each fault) | `docs/fault_pattern_analysis.md`, `outputs/patterns/`, `outputs/report/figures/12_fault_patterns.png` |
| Experiment log, decisions, acceptance rules | `registry/experiments.jsonl`, `registry/decisions.jsonl`, `docs/progress.md`, `docs/plan.md`, `docs/rules_v2.md`, `outputs/report/experiments.csv` |
| Notebook (loads data, explains features, trains, evaluates, predicts) | `notebooks/final_random_forest.ipynb` |
| Final model files and frozen settings | `models/final_rf_A.joblib`, `models/final_rf_B.joblib`, `models/final_alert_rule_{A,B}.json`, `models/final_config.json` |
| Predictions (every 15-minute row, per fleet) | `outputs/predictions/predictions_{A,B}_<fleet>.csv.gz` (confirmation fleets, final model), `outputs/predictions/predictions_dev_oof_{A,B}.csv.gz` (development out-of-fold, original and final scores) |
| Hyperparameter audit (18 saved Phase 2 settings) | `outputs/rf_audit/configs_{A,B}.csv` |
| Feature code | `src/p3features.py` (r_, d_, h_), `src/p3long.py` (l_, tested and rejected), Phase 2 features in `src/phase2/feats.py` |
| Training and prediction code | `src/final_rf.py` |
| Tests | `tests/test_phase3_core.py` |

Prediction files hold: `timestamp, set, chiller, model, label_14d, fault, scored, score, alert_open, new_alert`. `score` is the forest's probability (empty before the 30-day commissioning period and in data gaps); `alert_open` is 1 while an alert is open; `new_alert` is 1 on the row where it opens. Row order is the time order of each chiller.

## Sealed final-test fleets

The two sealed fleets (`final_test`, `final_test_irregular`) have **not** been opened, trained on or used to choose anything. The loaders refuse them unless the project's own authorisation step is run, which needs the project owner's written approval. Predictions for those fleets are therefore an **outstanding dependency**. After approval, `python phase3/src/final_rf.py fit-predict A <fleet>` writes the same prediction format (the model is re-fitted deterministically on the 24 development chillers).
Predictions that do exist are for the development out-of-fold set (in `outputs/oof/`) and the seven confirmation fleets (`pilot`, `rep1`–`rep3`, `stress`, `memoryless`, `irregular_dev`), which were looked at in Phase 2 and are not untouched test data.

## Install and run

Python 3.12, scikit-learn 1.8, numpy 2.5, pandas 3.1, xgboost 3.4, joblib; notebook needs `jupyter`, `nbformat`, `matplotlib`. From the project root:

```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python phase3/src/fault_patterns.py A         # pattern analysis (also B)
python phase3/src/p20_rf_final.py A            # random forest runs on development folds (also B); reused results are not re-run
python phase3/src/seeds.py A 43,44,45,46 p06:plus_degradation__rf    # seed repeats
python phase3/src/final_rf.py fit-predict A    # fit final model, write predictions (also B)
python phase3/src/final_tables.py              # comparison tables with confidence intervals
python -m jupyter nbconvert --to notebook --execute --inplace phase3/notebooks/final_random_forest.ipynb
python -m pytest phase3/tests -q               # 25 tests, including causality of every new feature
```
The first run builds and caches features (`outputs/cache/`), which takes some minutes; the final fit needs about 6 GB of memory.

## Model

`RandomForestClassifier`, 200 trees, depth 10, minimum leaf 200, no class weights, √features, seed 42 (frozen in Phase 2; the audit of all 18 saved settings in `outputs/rf_audit` shows no alternative with better fold-mean AP, chiller-mean AP or worst-fold AP, and none that beats it on a majority of chillers). Inputs: 53 Phase 2 history features plus 39 degradation features, all computed from readings at or before the prediction time. Alert rule: smoothed score (6-hour average) at or above a threshold for 4 consecutive readings opens an alert; it closes after 24 hours below; it expires after 7 days (a still-high score then notifies again; the Phase 2 rule used 14 days). The threshold is chosen on development out-of-fold scores to give about 0.5 false alerts per chiller-month, and is never tuned on other fleets.

Repair history (days since the last repair, repairs so far) lifts development AP to .80 but does not carry over: on irregular-schedule fleets AP drops to .50–.61 (sensor-only model .65, no-skill .20) with 1.1 false alerts per chiller-month, so it is excluded (`outputs/hist`, `outputs/robustness`).

Evidence for the choice of features, and what was tried and rejected (history-of-repairs features, long 14/30-day windows, weighting schemes, two-stage and per-fault-type models, LSTMs, alert rules), is in `docs/technical_report.md`, `outputs/report/experiments.csv` and the registry.

## Limitations

* Early warning reaches the 50 % target in variant A (53 %) and is at 50 ± 3 % in variant B with the 7-day expiry rule, but this depends on the alert rule; with the 14-day rule it is 47 % / 39 %. Alert precision is 65 % / 64 % (target 80 %) and timestamp precision 80 % is reached only at 34 % / 30 % recall (target 60 %).
* The data themselves limit what any model can do: with all faults pooled, no sensor separates the days 8–30 before a fault from healthy days better than AUC .59; only vibration (mechanical faults) and indoor / supply temperature (cooling faults) show something 14–21 days ahead. An oracle diagnostic that is allowed to see the simulator's hidden health state reaches only about 41–56 % early warning.
* About half of the false alerts come from harmless disturbances the simulator designed to look like faults (false precursors), and about 30 % come from real degradation that turns into a fault more than 14 days later and so counts as false under the 14-day definition.
* On the irregular-schedule confirmation fleet the final model (7-day alert expiry) produces 0.65 (A) and 0.58 (B) false alerts per chiller-month, above the 0.5 budget (14-day rule: 0.66 / 0.62), because the alert setting was chosen on regular development chillers; early-warning share there is .56 / .53.
* There is no pressure, flow or current sensor in this data, so those could not be analysed.
* The confirmation fleets are small (4 to 30 chillers per group), so group results are noisy.

## AI assistance

The Phase 3 work in this folder (analysis, code, experiments, tables and documents) was carried out by Claude Code (Anthropic) working in this repository at the project owner's direction. Every experiment and decision is logged in `registry/` (`ai_activity.jsonl` records the activity). Statements about the project owner's own use of AI tools and about the personal reasoning for the original 14-day horizon are the owner's to make and are not written here; see `docs/ai_usage_note.md` for the existing note.

## Experimental simulator variant (not part of the submission)

`phase3/docs/generator_experiment_v4.md` reports a separate generator variant ("precursor_v4": type-dependent degradation lead and shape, 15 % abrupt faults) with its own data (`data/fleet_v4_precursor/`), code (`phase3/src/v4/`) and outputs (`phase3/outputs_v4/`). It raised early warning for mechanical and heat-transfer faults, lowered it for cooling, and did not raise it overall at the same false-alert budget (development) while detection fell; holdout false alerts exceeded the budget. It is **not** used for the submission and is not a model improvement on the original benchmark.
