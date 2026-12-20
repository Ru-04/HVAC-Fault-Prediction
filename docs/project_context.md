# Project context

A running record of what happened. Scope and done-criteria are in [SCOPE.md](SCOPE.md).

## Current position
M0 to M7 done (G1, G2 and G3 passed). M8 complete except the user's review of the report and AI usage note. Data version: **v2**, frozen. Models frozen at tag `g3-freeze`.

## Decisions
| Date | Decision | Reason |
|------|----------|--------|
| 2026-12-19 | 18 months of data, about 14 faults | 6 months gives too few test events and too high a positive share |
| 2026-12-19 | Sample rows calibrate the simulator and are not copied | Their 2-hour drift contradicts gradual degradation |
| 2026-12-20 | Python 3.12.10 (user's change from 3.11) | Available locally; compatibility verified |
| 2026-12-20 | D4: 0.5 false alerts per month primary, 1 as trade-off; D5: all three models committed | User decision at G1 |
| 2026-12-20 | scikit-learn 1.8.0 | 1.10.0 was blocked by Windows Smart App Control |
| 2026-12-20 | Data version v2; v1 kept | G2 review: no harmless dips in training (user decision) |
| 2026-12-20 | Two-tier cleaning (flag or remove) | G2 review: 33 good readings removed (user request) |
| 2026-12-20 | Feature ablation on capacity ratios and load is required | G2 review (user decision) |
| 2026-12-20 | Local Git, no remote | User decision; assignment confidentiality |
| 2026-12-20 | **G2 approved**; data v2 frozen including set-point changes | User decision. No simulator changes to improve model results |
| 2026-12-20 | M4 to M8 run without pauses; G3 passes if verification passes | User pre-authorisation |
| 2026-12-20 | Seed-100 set: 90 days (2027-07-01 to 09-28), 3 faults, same physics and ranges as v2, counts scaled. Frozen before modelling | Feasibility checked with seeds 900 to 929 only; seed 100 not generated until M7 |

## Completed
### M0: setup
- **Built:** `.venv`, `requirements.txt`, folder structure, environment tests.
- **Verified:** `pytest tests/test_environment.py` gave 4 passed (rolling windows, Random Forest and plotting, XGBoost with early stopping and SHAP additivity, LSTM fit, save and reload). A notebook kernel ran on 3.12.10 (checked with pandas and XGBoost).
- **Observed:** the first load of TensorFlow after installing was slow, and one Keras test run stalled for 10 minutes and was stopped. Later runs passed. The cause was not established.
- **Be ready to explain:** why versions are pinned; why a smoke test is more than an import check.

### M1: specification (approved at G1, 2026-12-20)
- **Built:** [data_generation_spec.md](data_generation_spec.md), [data_generation_prompt.md](data_generation_prompt.md).
- **Verified by calculation:** the formulas give COP 5.10 and 317 kW for sample row 1 (sample 5.1, 320) and 4.53 and 357 kW for row 8 (sample 4.5, 355). The schedule gives 1,928 fault rows (3.68%) and 37.0%, 44.3%, 40.5% positive in train, validation and test.
- **Found:** a no-skill notifier every 14 days detects 100% of faults, 50% early, at 1.08 to 1.34 false alerts per month.

### M2: data generation
- **Built:** `src/generate_data.py`, `config/generation_config.json`, raw CSV and metadata.
- **Verified:** 8 generation tests passed. 52,216 raw rows, 14 episodes, 3.68% fault rows, same seed reproduces.
- **Be ready to explain:** why one seed spawns separate streams; why the hidden variable is not a feature.

### M3: cleaning and exploration (first submission)
- **Built:** `src/preprocessing.py`, `src/dataset_checks.py`, `src/eda.py`, `src/evaluation.py` (label and alert rules only), notebook 01, [data_quality_report.md](data_quality_report.md).
- **Verified:** 20 tests passed in total; notebook runs top to bottom.
- **Found:** no training efficiency dip is clear of a fault; a one-ratio rule detects 7 of 8 training faults; supply air alone reaches AUC 0.95 on cooling faults.
- **Errors caught and corrected:** a cleaning score counted flagged vibration as removed; a figure showed post-repair recovery as an "efficiency dip".
- **Be ready to explain:** why cleaning is causal; why vibration spikes are kept; why global IQR is rejected.

### M3 corrections (approved at G2)
- **Built:** data version v2; `src/cleaning_audit.py`, `src/version_compare.py`; versioned data folders; new tests (`test_data_versions.py`, `test_diagnostics.py`).
- **Changed:** cleaner now flags or removes and adds three indicator columns; `dataset_checks.py` adds no-skill, capacity-dependency and cooling-overlap measures.
- **Verified:** 38 tests passed; notebook 01 runs top to bottom; v1 reproduces byte for byte.
- **Found:** in v2 no single-threshold rule is far above chance. Output per load equals simulated capacity by construction. Good readings removed fell from 33 to 7, scored on the data that motivated the change.
- **Errors caught and corrected:** a check crashed on missing values; the overlap figure and its numbers selected different rows; two new tests assumed a flag-only band and a harmless load step that the cleaner does not have.
- **Be ready to explain:** why v2 is harder; why the capacity ratio is so informative here; what the 0.95 did and did not mean; why 33 to 7 is optimistic.

### M4: features, target and split
- **Built:** `src/features.py` (70 causal features and `docs/feature_dictionary.md`), `src/dataset.py` (label, purge, unknown outcomes), notebook 02.
- **Decisions:** expected-reading regressions fitted on healthy training rows only; no date or season features; onsets come from the observed `Fault` column, not simulator metadata; first 7 days are warm-up; an outcome is unknown if a gap of 12 h or more lies in the next 14 days **[assumption: shorter gaps cannot hide a whole episode]**.
- **Effect on scored rows:** train 29,024 to 28,352 (warm-up), validation 8,591 to 8,456 (48 h gap), test unchanged at 8,688.
- **Ablation sets:** all 70, no capacity ratios 64, no load-derived 58. A test confirms no feature in the last set reacts to the load reading. Vibration and supply air temperature still carry weak load information.
- **Verified:** 8 feature and target tests passed (future readings never change past features; training-only fitting; no dependence on `Fault`; labels match the event schedule; purge).
- **Be ready to explain:** why purge 14 days; why unknown is not 0; why residual features; why raw weather columns are a risk.

### M5: models, and G3
- **Built:** `src/modeling.py`, `src/train_models.py`, `src/select_thresholds.py`, `src/verify_g3.py`, nine models in `models/`, `models/frozen.json`. [G3_verification.md](G3_verification.md).
- **Search:** Random Forest 8 settings, XGBoost 8, LSTM 4; chosen by validation average precision. Ablation variants reuse the chosen settings.
- **LSTM choices:** 24 inputs, 192 steps, one layer, dropout 0.3, training sequences every hour (neighbours overlap 99%), standardised on training rows, no sequence across a gap longer than 1 h.
- **Class weighting:** tried for all three. Chosen: weighted for Random Forest and XGBoost, unweighted for LSTM. Differences are within the noise of 3 validation faults.
- **Fair comparison:** every approach is scored and alerted on the same rows (a reading exists, 7 days of history, 48 h without a long gap).
- **Validation choice, named before any test score:** XGBoost.
- **Found:** at 1 false alert per month several operating points keep an alert open most of the time. Ablated variants often score as well as the full ones on validation.
- **Errors caught and corrected:** the LSTM scaler indexed rows as columns (the run failed while its wrapper reported success); a count was not JSON serialisable; the alert loop was slow and was rewritten, with a test against the old logic.
- **G3:** all checks passed; passed under the user's pre-authorisation on 2026-12-20.
- **Be ready to explain:** bagging against boosting; why early stopping on 3 validation faults is fragile; why a low threshold can look good.

### M6: evaluation and interpretability
- **Built:** `src/evaluate.py`, `src/report_figures.py`, `src/analyse_errors.py`, `src/model_comparison.py`, [model_comparison.md](model_comparison.md), notebook 04, figures 16 to 26, test predictions.
- **Run:** the test period was scored once, after `g3-freeze`. No model, feature, threshold or rule changed afterwards.
- **Verified:** 57 tests passed, including the prediction-file format test; notebook 04 runs top to bottom; 31,392 prediction rows (3 models by 10,464 timestamps).
- **Result:** test AP 0.53 (XGBoost), 0.56 (Random Forest), 0.64 (LSTM) against a no-skill 0.46. At budget 0.5 the faults warned 7 days early were 0, 0 and 1 of 3, the vibration rule 2 of 3; all models exceeded the budget (0.56 to 1.12 false alerts per month).
- **Recorded before seed 100:** validation choice stays XGBoost; LSTM is the candidate to carry forward (this uses test results); nothing is deployable.
- **Errors caught and corrected:** an earlier working note linked the false alerts to harmless disturbances; against the base rate (such disturbances precede 58% of healthy timestamps) that is weak evidence, and the report says so.
- **Deferred [C]:** score recalibration and a walk-forward backtest. Calibration was checked and fails.
- **Be ready to explain:** why average precision is read against the positive share; why the drop from validation to test; why SHAP is not cause.

### M7: robustness test
- **Built:** `data/raw/stress100` (seed 100, generated for the first time after `g3-freeze` and M6), `outputs/metrics/stress_*`, figures 27 to 29, [robustness_notes.md](robustness_notes.md).
- **Run:** `evaluate.py stress` with the frozen files (checksums verified by the script). Nothing refitted or changed.
- **Result:** budget 0.5, early warnings of 3: Random Forest 2, XGBoost 1, LSTM 1, vibration rule 1. Average precision 0.73 to 0.75 against a no-skill 0.65. Model ranking differs from test.
- **Conclusion:** no model is consistently best; the LSTM preference recorded before the run did not clearly hold.
- **Be ready to explain:** why average precision cannot be compared across sets with different positive shares; why one extra set of the same simulator proves little.

### M8: report and delivery
- **Built:** [report.md](report.md) and `report.pdf` (2 pages), [README](../README.md), [ai_usage_note.md](ai_usage_note.md) (draft), [walkthrough_notes.md](walkthrough_notes.md), [project_summary.md](project_summary.md), `requirements-lock.txt`, `src/what_if.py`, `src/build_report.py`.
- **Clean run:** fresh clone and new virtual environment. Raw data, cleaned data, features, scores, metrics and predictions identical to the committed ones; timings and last-digit rounding differ. 57 tests passed there. The committed models also score in a fresh clone without retraining.
- **Found by the clean run:** `dataset_checks.py` was missing from the run instructions, and two G2 result files lacked fields added to the scoring code later. No existing value changed.
- **Second clean run:** commit `c26cf6f`, all 22 README commands in one pass, 57 tests, same predictions and operating points. Evidence in [handover.md](handover.md).
- **Fixed in the final check:** documents now say that simple rules match the models on average precision.
- **Not verified:** another machine or operating system; `requirements.txt` is Windows and CPU only as tested.
- **Open for the user:** review the report, rewrite the AI usage note, prepare the walkthrough.

## Reproduce
```
python src/generate_data.py
python src/generate_data.py --config config/generation_config_v1.json
python src/preprocessing.py
python src/dataset_checks.py
python src/features.py
python src/train_models.py rf
python src/train_models.py xgb
python src/train_models.py lstm
python src/select_thresholds.py
python src/verify_g3.py
python src/evaluate.py test
python src/generate_data.py --config config/generation_config_stress.json
python src/evaluate.py stress
python src/analyse_errors.py
python src/report_figures.py
python src/model_comparison.py
python src/build_notebooks.py 01 02 03 04
python src/eda.py
python src/version_compare.py
python src/cleaning_audit.py --label after
pytest tests
```

## Known environment issues
- scikit-learn is held at 1.8.0: Windows Smart App Control blocked a file in 1.10.0. No security setting was changed.
- One Keras test run stalled for 10 minutes on first use after installation. Later runs passed. Cause unknown.
- Windows ran out of virtual memory (WSL holds about 15 GB) when nine test processes ran at once, and processes died without output. Run at most three at a time.
- 2026-12-20: Application Control blocked a matplotlib file once during a parallel test run (3 environment tests failed; four other processes wrote no output, cause unknown). An immediate re-run passed all 38. No security setting was changed. M8 (clean run from a fresh environment) should watch for this.

## Assumptions
Listed with [A] labels in the specification.

## Limitations
- Synthetic data only; the same people write the simulator and the models.
- Three validation and three test faults; eight training faults (two of them cooling).
- Harmless dips are placed using the fault schedule, so they never coincide with degradation.
- TensorFlow runs on CPU only.

## Open questions
None waiting for a decision.
