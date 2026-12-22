# HVAC Fault Prediction

A machine learning project for early fault prediction in HVAC chillers using 15-minute sensor readings.

All data in this project is synthetic. The assignment and the data are confidential: keep the repository and the submission files private and share them only with authorized evaluators.

## 1. Project overview

The goal is to estimate whether a new chiller fault will occur within the next 14 days, with the aim of warning the maintenance team at least seven days before failure. An early warning can help maintenance teams plan inspections and reduce unexpected downtime.

The project uses synthetic data because the assignment provides only a small sensor-data sample. The simulator represents weather, cooling demand, equipment load, efficiency, power consumption, temperature, vibration, and gradual degradation.

Three fault types are simulated:

- Mechanical degradation
- Heat-transfer degradation
- Cooling performance degradation

The work has two parts, which this README keeps apart:

| Part | What it is | Main files |
| --- | --- | --- |
| **Original assignment** | One simulated chiller, 18 months (2026-01-01 to 2027-06-30), about 14 fault episodes, chronological train / validation / test split. Random Forest, XGBoost and LSTM compared with simple threshold rules. | `src/`, `notebooks/`, `data/raw/v2/`, `models/`, `outputs/`, `docs/report.md` |
| **Additional fleet experiments** | Many simulated chillers with different equipment parameters and fault schedules, so that results can be checked on equipment the model has not seen. This part produced the final model. | `src/generate_fleet.py`, `src/phase2/`, `phase3/`, `experiments/` |

The original assignment uses one chiller and a chronological train/validation/test split. The follow-up experiments use multiple chillers and combine chronological validation with equipment-based holdouts to investigate generalization. Random Forest, XGBoost and LSTM were compared. The selected final model is a Random Forest with 92 features.

**Solution to submit:** Original A, the frozen Random Forest described in section 8. Variant B is a supplementary robustness comparison. Experiments that were tried and rejected (simulator versions V4 and V5) are documented but are not part of the solution.

## 2. Project workflow

```text
Synthetic sensor data
        |
Data exploration and cleaning
        |
Historical feature engineering
        |
14-day prediction label
        |
Model training and validation
        |
Model comparison and selection
        |
Fault-risk predictions and maintenance alerts
```

The preprocessing pipeline handles missing values, duplicates, timestamp gaps, impossible readings and sensor anomalies. Features are computed from current and historical readings; unknown prediction outcomes are excluded rather than labelled healthy.

## 3. Dataset generation

- **Original chiller.** `src/generate_data.py` simulates one chiller from `config/generation_config.json` (seed 42): outdoor weather, cooling demand, load, efficiency, power, COP, supply and return temperature, vibration and fault episodes with gradual degradation and recovery. Controlled data-quality problems are added and logged: missing values, duplicate timestamps, gaps, noise, invalid values, frozen sensors and outliers. A second set with seed 100 (`config/generation_config_stress.json`) is used only as a robustness check. The specification is in `docs/data_generation_spec.md` and the prompt in `docs/data_generation_prompt.md`.
- **Fleet.** `src/generate_fleet.py` calls the same generator once per chiller with its own seed, equipment parameters and fault schedule. Sets are `development` (24 chillers), several confirmation sets, and two sealed final-test sets (`final_test`, regular schedule; `final_test_irregular`, irregular schedule; 8 chillers each). Variant A reports the load against available capacity and variant B against rated capacity; both come from the same simulated equipment. Seeds are stored in `data/fleet_v3/<set>/manifest.json`.
- **Instruction records.** The exact instructions to the AI assistant are not kept word for word; see `phase3/docs/data_generation_prompt_RECONSTRUCTED.md` and `AI_USAGE.md`.

## 4. Data exploration and preprocessing

`notebooks/01_data_exploration.ipynb` covers class imbalance, correlations, seasonality, sensor behaviour before faults, temporary abnormalities and data quality (`docs/data_quality_report.md`). `src/preprocessing.py` removes duplicates, marks gaps, and handles invalid values, frozen sensors and spikes with rules fitted on the first 30 days of each chiller only; real abnormalities are kept. Rows before the 30-day commissioning period, rows inside data gaps and rows during a fault are not scored.

## 5. Feature engineering and label

- **Label:** 1 if a new fault begins within the next 14 days (a fault counts as new if none was active in the previous 24 hours). Rows whose future is unknown (end of data, long gaps) are excluded.
- **Base features (53).** Current and lagged sensor values, physical ratios such as output per load and return minus supply temperature, and rolling means and trends up to 8 days. All use past readings only (`src/features.py`, `src/phase2/feats.py`, dictionary in `docs/feature_dictionary.md`).
- **Degradation features (39, prefix `d_`).** Each signal compared with the same chiller's own earlier behaviour (`phase3/src/p3features.py`). The final model uses 53 + 39 = 92 features.
- Leakage is tested explicitly (`tests/`, `phase3/tests/`, `docs/improvement/leakage_audit.md`).

## 6. Model training and comparison

| | Original assignment (test period 2027-03-14 to 2027-06-30, 3 faults) | Fleet experiments (24 development chillers, out-of-fold) |
| --- | --- | --- |
| Random Forest | average precision 0.562 | 0.667 |
| XGBoost | 0.527 | 0.649 |
| LSTM | 0.635 | 0.587 |
| No-skill level | 0.46 | about 0.30 |

Sources: `docs/model_comparison.md` and `phase3/docs/technical_report.md`. The original test has only three faults, so one fault changes event counts by 33 points and no model is consistently best. In the fleet experiments Random Forest and XGBoost cannot be separated once chiller-to-chiller spread is counted, so the simpler Random Forest was kept. Simple one-signal rules reach similar average precision, which is why the results are described as weak. Validation is chronological (four cuts, 2026-06-01 to 2027-03-01) crossed with four groups of chillers, with a 14-day purge between training and validation data.

## 7. Python version and dependencies

- Python 3.12.10, Windows 11, CPU only. The pinned versions are in `requirements.txt`; `requirements-lock.txt` lists every installed package.
- Main libraries: numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.8.0, xgboost 3.4.1, tensorflow 2.22.0 and keras 3.16.0 (LSTM only), shap 0.54.1, matplotlib 3.11.2.
- scikit-learn stays at 1.8.0 because Windows Smart App Control blocked a file in version 1.10.0.
- The Random Forest pipeline does not import TensorFlow or Keras.

## 8. Directory structure

```text
README.md, AI_USAGE.md          this file and the AI usage disclosure
report/                         final two-page report
requirements.txt, requirements-lock.txt
config/                         data-generation parameters
data/raw/                       original single-chiller datasets (v1, v2, stress100)
data/fleet_v3/                  fleet datasets (private archive only, see section 12)
src/                            original pipeline; src/phase2/ fleet code; src/generate_fleet.py
notebooks/                      four notebooks of the original assignment
models/                         original RF, XGBoost and LSTM models
outputs/                        original metrics, figures and predictions; outputs/exp/ fleet experiments
experiments/                    fleet experiment code, configurations and registries
phase3/                         final model and evaluation
  models/                       frozen final forests, alert rules and configuration
  src/, src/submission/         feature, training and evaluation code; scoring and verification code
  outputs_submission/           metrics, final-test predictions (sealed/), verification results
  docs/                         reports, final-test report, verification
  tests/, tests_v5/, tests_submission/
presentation/demo_original_A.py read-only demonstration of the saved model
tests/                          tests of the original pipeline and fleet code
docs/                           reports and specifications; docs/cleanup_register.csv lists removed files
```

## 9. Installation

### Prerequisites

- Python 3.12 (the version recorded above).
- Git, if cloning instead of extracting the submission archive.
- Internet access for installing dependencies.
- About 2 GB of disk space for the extracted archive and several GB of memory for the feature rebuild.

### Step 1 — Get the project

Clone the private repository after receiving access:

```bash
git clone https://github.com/Ru-04/HVAC-Fault-Prediction.git
cd HVAC-Fault-Prediction
```

The repository holds code, notebooks, documents, models and result tables. The large generated datasets and the full set of out-of-fold files are in the private submission archive (section 12). Extract that archive with its original directory structure and open a terminal in the extracted project root (the directory containing `requirements.txt`) to reproduce results.

### Step 2 — Create a virtual environment

Windows PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Linux or macOS:

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Use the pinned dependency versions rather than upgrading individual libraries. No API key is needed.

## 10. Run the project

Run the following commands from the project root. They use the saved model and do not retrain it. Commands are shown for Windows PowerShell; on Linux or macOS use `.venv/bin/python -B` and forward slashes.

### Step 1 — Verify the frozen model

```powershell
.\.venv\Scripts\python.exe -B phase3\src\submission\frozen_manifest.py verify
```

A successful verification lists `"files_checked": 24` and empty lists for changed and missing files.

### Step 2 — Run the saved Random Forest demonstration

```powershell
.\.venv\Scripts\python.exe -B presentation\demo_original_A.py
```

The demonstration applies the existing model to non-sealed demonstration fleets (`pilot`, `irregular_dev`) and prints evaluation metrics, including fault detection, warning lead time and false alerts. These fleets are not the independent final test. It needs `data/fleet_v3/` from the archive. For a faster demonstration using existing saved scores, append `--saved`.

### Step 3 — View the independent final-test results

```powershell
.\.venv\Scripts\python.exe -B presentation\demo_original_A.py --final
```

This displays saved final-test results without reopening, retraining or rescoring the sealed test data. The frozen model must not be overwritten: do not run `phase3/src/final_rf.py fit-predict` in place and do not rerun the sealed final test (its runner refuses a second run). For further training experiments, use a separate working copy and development data only.

### Try a different alert rule

```powershell
.\.venv\Scripts\python.exe -B phase3\src\submission\what_if_alert.py --variant A --threshold 0.55 --k 24 --expiry 14
```

This re-evaluates the alert rule on non-sealed fleets. Nothing is written to disk.

## 11. Reproduce the results

Run the steps one at a time; running many Python processes at once exhausted virtual memory on the development PC. Use `python -B` to avoid byte-code files.

**A. Original single-chiller assignment** (with the virtual environment active; `python` below is that environment's interpreter)

```powershell
python src/generate_data.py                                              # raw data v2, seed 42
python src/generate_data.py --config config/generation_config_v1.json    # earlier version, used by one test
python src/preprocessing.py
python src/features.py
python src/train_models.py rf
python src/train_models.py xgb
python src/train_models.py lstm                                          # needs TensorFlow, see section 13
python src/select_thresholds.py
python src/evaluate.py test
python src/generate_data.py --config config/generation_config_stress.json
python src/evaluate.py stress
python src/analyse_errors.py
python src/model_comparison.py
```

`src/evaluate.py` refuses to run if a frozen file changed after `select_thresholds.py`. Re-running the training steps replaces the frozen record, so score the saved models with `evaluate.py` only. Further scripts (`eda.py`, `dataset_checks.py`, `report_figures.py`, `build_notebooks.py`, `build_report.py`) rebuild figures, notebooks and the original two-page report.

**B. Fleet data** (deterministic; a regenerated pilot fleet had the same content as the saved one in all 12 files)

```powershell
python src/generate_fleet.py --set pilot --n 6 --months 12 --out data/fleet_v3
python src/generate_fleet.py --set development --n 24 --months 18
```

Other sets and their sizes are listed in the manifests under `data/fleet_v3/`. The sealed final-test fleets are already generated and must not be opened for tuning.

**C. Metrics of the frozen model on development and confirmation fleets** (about 7 minutes with caches, 16 minutes without; writes `phase3/outputs_submission/metrics/`)

```powershell
python phase3/src/submission/original_report.py A
python phase3/src/submission/original_report.py B
python phase3/src/submission/alert_check.py A
python phase3/src/submission/build_tables.py
```

On a clean extraction the recomputed tables were identical to the saved ones (largest difference 0.0).

**D. Final-test tables from the saved scores** (the scoring itself was run once and cannot be repeated)

```powershell
python phase3/src/submission/full_report.py sealed       # rewrites phase3/docs/final_test_report.md
```

**E. Tests and verification**

```powershell
python -m pytest tests phase3/tests phase3/tests_v5 phase3/tests_submission -q
python phase3/src/submission/run_tests.py                 # every suite in its own process; writes phase3/outputs_submission/test_results.json
python phase3/src/submission/verify_submission.py         # writes phase3/docs/submission_verification.md
```

The results of the last run are in `phase3/docs/submission_verification.md`.

## 12. Large files and the private archive

GitHub holds code, notebooks, documents, small models and result tables. These are in the private submission archive only because of their size:

| Content | Archive path |
| --- | --- |
| Fleet datasets, including the two sealed final-test sets | `data/fleet_v3/` |
| Out-of-fold predictions and models of the fleet experiments | `outputs/exp/oof/`, `outputs/exp/models/`, `phase3/outputs/oof/` |
| Predictions on the confirmation fleets | `phase3/outputs/predictions/` |
| Rehearsal run (non-sealed) | `phase3/outputs_submission/rehearsal/` |

The archive is `hvac_chiller_submission_original_A.zip` with its `.manifest.csv` (path, size, SHA-256) and `.sha256` file. It is kept private and is not published on any public file-sharing service. Extract it with the original structure; do not substitute a different dataset or model. If a generated dataset is missing, the data can be regenerated with section 11 B.

## 13. Final model and results

The frozen Random Forest predicts risk of a new fault within 14 days (200 trees, depth 10, minimum leaf 200, 92 features, seed 42). Its alert mechanism opens an alert after 48 consecutive 15-minute readings meet the configured threshold of 0.45709, closes it after 48 hours below threshold, and expires it after seven days. Model, alert rules and configuration are in `phase3/models/` (`final_rf_A.joblib`, `final_alert_rule_A.json`, `final_config.json`).

Variant A is the primary final solution. Variant B is a supplementary robustness comparison using a different interpretation of chiller load. Both were evaluated once on 16 sealed chillers and 144 eligible fault events. The model, thresholds and alert rules were not changed after this evaluation.

| Metric | Variant A | Variant B |
| --- | ---: | ---: |
| Accuracy | 82.5% | 82.3% |
| Precision | 70.9% | 71.5% |
| Recall | 55.4% | 52.9% |
| F1 | 0.622 | 0.608 |
| Average precision | 0.703 | 0.695 |
| ROC-AUC | 0.839 | 0.831 |
| Brier score | 0.132 | 0.135 |
| Faults detected | 133/144 (92.4%) | 129/144 (89.6%) |
| Warned at least seven days early | 79/144 (54.9%) | 79/144 (54.9%) |
| Mean lead time | 7.6 days | 7.7 days |
| False alerts per chiller-month | 0.565 | 0.510 |

Precision, recall and F1 are timestamp-level metrics; detection and lead time are event-level metrics. A fault counts as detected if an alert opened within the 14 days before it, which is not the same as being warned 14 days ahead. The percentage output (`failure_probability_percent` = score x 100) is a risk score, not a guaranteed calibrated probability.

Results by schedule (variant A): regular fault schedule, 8 chillers, 80 faults: precision 0.769, recall 0.594, 96.2% detected, 62.5% warned early, 0.536 false alerts per chiller-month. Irregular schedule, 8 chillers, 64 faults: precision 0.634, recall 0.503, 87.5% detected, 45.3% warned early, 0.595 false alerts. Intervals and the comparison with the development results are in `phase3/docs/final_test_report.md`.

**Test prediction locations**

| File | Content |
| --- | --- |
| `outputs/predictions/test_predictions.csv` | Original assignment, test period, every timestamp with probability in percent |
| `outputs/predictions/stress_predictions.csv` | Original assignment, seed-100 robustness set |
| `phase3/outputs_submission/sealed/predictions_final_test_{A,B}.csv.gz` | Final test, regular schedule, every timestamp |
| `phase3/outputs_submission/sealed/predictions_final_test_irregular_{A,B}.csv.gz` | Final test, irregular schedule, every timestamp |

The final-test files have the columns `timestamp, set, variant, chiller, label_14d, fault, scored, score, failure_probability_percent, alert_open, new_alert`. Only rows with `scored` = 1 enter the metrics.

## 14. Limitations

- All sensor data is synthetic, so performance on real chillers remains unverified.
- Targets that were not met on the final test: pooled precision (0.709 against 0.75), false alerts per chiller-month (0.565 for A and 0.510 for B against 0.5) and fault detection for A (92.4% against 95%).
- Only about half of the faults are warned seven or more days ahead (54.9%); heat-transfer faults are warned late.
- Irregular fault schedules and weak early degradation signals remain challenging: on the irregular-schedule fleet precision, average precision, ROC-AUC and detection are below the development results. Regular fault spacing flatters any model, because a rule that only counts days since the last fault reaches average precision 0.775 on regular development chillers (Random Forest 0.667).
- The simulator and the model were written by the same side, so the data may contain structure that the model finds because of how it was built.
- Random Forest scores are not calibrated; the percentage is a ranking score.
- The development fleets and the confirmation fleets were examined during Phase 2, so only the two sealed fleets are untouched test data.
- The LSTM could not be retrained or reloaded on the Windows development PC, and `tests/test_environment.py::test_keras_lstm_fit_save_load` fails there because Smart App Control blocks TensorFlow's unsigned files. See `phase3/docs/submission_verification.md` for the Linux-container result. Do not disable security protections to run it.
- A vulnerability scan of the dependencies is reported in the verification document.
- The project is a research prototype and is not ready for production maintenance decisions without validation on real equipment data.

## 15. Supporting documents and AI disclosure

- Final two-page report: `report/final_report.pdf`.
- AI usage disclosure: `AI_USAGE.md`.
- Final-test results in detail: `phase3/docs/final_test_report.md`; verification and test results: `phase3/docs/submission_verification.md`.
- Earlier reports kept as history: `docs/report.pdf` (original assignment), `docs/improvement/` (fleet experiments), `phase3/docs/technical_report.pdf`, and `phase3/docs/v5_report.md` (a rejected experiment).
- Removed or excluded files: `docs/cleanup_register.csv`.

AI assistants were used to support implementation, analysis, debugging and documentation. `AI_USAGE.md` describes their specific contributions.
