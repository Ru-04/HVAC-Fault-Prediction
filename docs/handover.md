# Handover for review

Status on 2026-12-20: M0 to M8 are built. **Not submitted.** The report and the AI usage note wait for the candidate's
review. All data is synthetic.

## Bottom line

- No model is good enough to deploy, and none is consistently best.
- XGBoost was chosen on validation and did not hold up on test.
- One-signal threshold rules are competitive with all three models.
- The scores are not calibrated probabilities.

## 1. Model and baseline comparison (test period, 3 faults)

The vibration, COP, supply temperature and output/load rules, "always alert" and the fixed schedule are the baselines.
"Early" means warned at least 7 days ahead. Fixed-schedule values are expected values.

### Thresholds chosen for 0.5 false alerts per month on validation

| Approach | AP | Precision | Recall | F1 | Detected | Early | Mean lead d | False alerts / month | Time in alert |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.56 | 0.57 | 0.31 | 0.40 | 3 | 0 | 3.6 | 0.84 | 32% |
| XGBoost | 0.53 | 0.53 | 0.20 | 0.28 | 3 | 0 | 4.4 | 1.12 | 28% |
| LSTM | 0.64 | 0.56 | 0.48 | 0.52 | 3 | 1 | 5.9 | 0.56 | 45% |
| Vibration rule | 0.54 | 0.51 | 0.38 | 0.43 | 3 | 2 | 6.4 | 1.12 | 43% |
| COP rule | 0.45 | 0.37 | 0.10 | 0.15 | 2 | 1 | 5.4 | 0.56 | 15% |
| Supply temp. rule | 0.61 | 0.69 | 0.30 | 0.42 | 2 | 0 | 1.3 | 0.28 | 24% |
| Output/load rule | 0.61 | 0.76 | 0.33 | 0.46 | 2 | 1 | 8.3 | 0.28 | 21% |
| Always alert | 0.46 | 0.00 | 0.00 | 0.00 | 0 | 0 | - | 0.00 | 0% |
| Fixed schedule | - | - | - | - | 1.50 | 0.76 | - | 0.49 | - |

| Approach | E12 mechanical | E13 cooling | E14 heat transfer |
|---|---|---|---|
| Random Forest | late, 3.2 d | late, 1.6 d | late, 6.0 d |
| XGBoost | late, 2.9 d | late, 4.7 d | late, 5.5 d |
| LSTM | late, 1.2 d | late, 3.7 d | early, 12.9 d |
| Vibration rule | early, 8.0 d | late, 2.3 d | early, 8.8 d |
| COP rule | early, 7.3 d | missed | late, 3.6 d |
| Supply temp. rule | missed | late, 1.9 d | late, 0.8 d |
| Output/load rule | missed | late, 3.9 d | early, 12.6 d |
| Always alert | missed | missed | missed |

### Thresholds chosen for 1.0 false alerts per month on validation

| Approach | AP | Precision | Recall | F1 | Detected | Early | Mean lead d | False alerts / month | Time in alert |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.56 | 0.51 | 0.87 | 0.65 | 3 | 2 | 8.7 | 0.84 | 80% |
| XGBoost | 0.53 | 0.46 | 0.88 | 0.60 | 3 | 3 | 9.6 | 1.40 | 93% |
| LSTM | 0.64 | 0.56 | 0.48 | 0.52 | 3 | 1 | 5.9 | 0.56 | 45% |
| Vibration rule | 0.54 | 0.45 | 0.89 | 0.60 | 3 | 3 | 10.5 | 1.12 | 90% |
| COP rule | 0.45 | 0.45 | 0.20 | 0.28 | 2 | 0 | 6.2 | 0.56 | 20% |
| Supply temp. rule | 0.61 | 0.52 | 0.97 | 0.68 | 3 | 2 | 7.7 | 1.12 | 87% |
| Output/load rule | 0.61 | 0.75 | 0.40 | 0.52 | 2 | 1 | 9.1 | 0.28 | 25% |
| Always alert | 0.46 | 0.46 | 1.00 | 0.63 | 3 | 1 | 5.3 | 1.12 | 100% |
| Fixed schedule | - | - | - | - | 3 | 1.52 | - | 0.97 | - |

### Average precision across the three evaluations

No-skill level: validation 0.49, test
0.46, seed 100 0.65.

| Approach | Validation | Test | Seed 100 |
|---|---|---|---|
| Random Forest | 0.81 | 0.56 | 0.73 |
| XGBoost | 0.82 | 0.53 | 0.73 |
| LSTM | 0.82 | 0.64 | 0.75 |
| Vibration rule | 0.63 | 0.54 | 0.74 |
| COP rule | 0.60 | 0.45 | 0.75 |
| Supply temp. rule | 0.71 | 0.61 | 0.76 |
| Output/load rule | 0.73 | 0.61 | 0.73 |
| Always alert | 0.49 | 0.46 | 0.65 |

## 2. Independent robustness results (seed 100)

90 new days, configuration committed before any model was trained, scored with no refitting. Independent of model
development, but from the same simulator.

### 0.5 false alerts per month

| Approach | AP | Precision | Recall | F1 | Detected | Early | Mean lead d | False alerts / month | Time in alert |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.73 | 0.78 | 0.39 | 0.52 | 3 | 2 | 7.2 | 0.68 | 36% |
| XGBoost | 0.73 | 0.72 | 0.27 | 0.39 | 2 | 1 | 6.6 | 0.34 | 34% |
| LSTM | 0.75 | 0.66 | 0.30 | 0.41 | 2 | 1 | 4.9 | 0.68 | 24% |
| Vibration rule | 0.74 | 0.82 | 0.19 | 0.31 | 1 | 1 | 9.4 | 0.34 | 20% |
| COP rule | 0.75 | 0.00 | 0.00 | 0.00 | 0 | 0 | - | 0.00 | 5% |
| Supply temp. rule | 0.76 | 0.78 | 0.38 | 0.51 | 2 | 2 | 10.2 | 0.68 | 28% |
| Output/load rule | 0.73 | 0.89 | 0.28 | 0.43 | 2 | 1 | 4.7 | 0.00 | 20% |
| Always alert | 0.65 | 0.00 | 0.00 | 0.00 | 0 | 0 | - | 0.00 | 0% |
| Fixed schedule | - | - | - | - | 1.50 | 0.75 | - | 0.37 | - |

| Approach | S01 mechanical | S02 cooling | S03 heat transfer |
|---|---|---|---|
| Random Forest | early, 7.0 d | early, 9.3 d | late, 5.3 d |
| XGBoost | early, 7.1 d | missed | late, 6.1 d |
| LSTM | missed | early, 8.2 d | late, 1.6 d |
| Vibration rule | early, 9.4 d | missed | missed |
| COP rule | missed | missed | missed |
| Supply temp. rule | early, 13.2 d | early, 7.3 d | missed |
| Output/load rule | missed | early, 7.8 d | late, 1.6 d |
| Always alert | missed | missed | missed |

### 1.0 false alerts per month

| Approach | AP | Precision | Recall | F1 | Detected | Early | Mean lead d | False alerts / month | Time in alert |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.73 | 0.73 | 1.00 | 0.84 | 3 | 0 | 2.4 | 1.35 | 80% |
| XGBoost | 0.73 | 0.67 | 1.00 | 0.80 | 3 | 1 | 5.4 | 0.68 | 87% |
| LSTM | 0.75 | 0.66 | 0.30 | 0.41 | 2 | 1 | 4.9 | 0.68 | 24% |
| Vibration rule | 0.74 | 0.72 | 0.63 | 0.67 | 3 | 2 | 7.7 | 1.01 | 55% |
| COP rule | 0.75 | 0.81 | 0.11 | 0.19 | 1 | 0 | 2.3 | 0.00 | 9% |
| Supply temp. rule | 0.76 | 0.65 | 1.00 | 0.79 | 3 | 1 | 5.2 | 0.68 | 86% |
| Output/load rule | 0.73 | 0.86 | 0.33 | 0.48 | 2 | 2 | 10.5 | 0.00 | 25% |
| Always alert | 0.65 | 0.65 | 1.00 | 0.79 | 3 | 0 | 1.0 | 1.01 | 88% |
| Fixed schedule | - | - | - | - | 3 | 1.50 | - | 0.74 | - |

## 3. Feature ablation

| Model | Features | Inputs | Validation AP | Test AP | Test at 0.5: early, FA/month | Test at 1.0: early, FA/month | Seed 100 AP | Seed 100 at 0.5: early, FA/month | Seed 100 at 1.0: early, FA/month |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | all | 70 | 0.814 | 0.562 | 0, 0.84 | 2, 0.84 | 0.735 | 2, 0.68 | 0, 1.35 |
| Random Forest | without capacity ratios | 64 | 0.784 | 0.608 | 1, 1.68 | 2, 1.40 | 0.740 | 2, 0.34 | 1, 1.01 |
| Random Forest | without load-derived | 58 | 0.794 | 0.615 | 1, 0.84 | 1, 0.84 | 0.834 | 0, 0.34 | 1, 0.68 |
| XGBoost | all | 70 | 0.823 | 0.527 | 0, 1.12 | 3, 1.40 | 0.728 | 1, 0.34 | 1, 0.68 |
| XGBoost | without capacity ratios | 64 | 0.833 | 0.585 | 2, 0.56 | 1, 1.12 | 0.773 | 1, 0.34 | 1, 1.01 |
| XGBoost | without load-derived | 58 | 0.837 | 0.595 | 1, 1.40 | 2, 0.84 | 0.816 | 1, 0.34 | 1, 0.34 |
| LSTM | all | 24 | 0.818 | 0.635 | 1, 0.56 | 1, 0.56 | 0.753 | 1, 0.68 | 1, 0.68 |
| LSTM | without capacity ratios | 23 | 0.802 | 0.588 | 1, 0.28 | 0, 0.84 | 0.733 | 1, 0.68 | 1, 0.68 |
| LSTM | without load-derived | 19 | 0.748 | 0.623 | 1, 0.84 | 2, 1.12 | 0.862 | 3, 0.34 | 3, 0.68 |

Removing the capacity ratios, or everything derived from load, does not consistently hurt. No variant is selected from
these numbers: that would be selecting on test or seed 100.

## 4. Leakage verification

| Risk | Control | How it was checked |
|---|---|---|
| Future readings in features | Backward-looking windows only | `tests/test_features.py`: changing future values leaves earlier features unchanged |
| Test readings influencing development | Training code loads only rows before the test period | `docs/G3_verification.md`: altering all test readings changed validation scores by at most 5e-07 |
| Label windows crossing splits | 14-day purge | `tests/test_features.py`; G3 split dates |
| Wrong label or sequence alignment | Label is onset in (t, t+14 d] | G3: all 40,248 known rows and 500 LSTM sequences |
| Simulator metadata as input | Labels come from the `Fault` column | G3: all model inputs are in the feature dictionary and no pipeline module reads metadata |
| Fitting on validation or test | Cleaning values, expected-reading fits and scalers use training rows | `tests/test_preprocessing.py`, `tests/test_features.py` |
| Thresholds tuned on test | Chosen on validation, then frozen with checksums | `models/frozen.json`; `evaluate.py` refuses to run if a frozen file changed |

**Order of events, from the Git history:** seed-100 configuration committed in `8f4a840` (before features or models);
`frozen.json` created in `b7a8c50` (tag `g3-freeze`) and never changed; test results first appear in `49acd71`; seed-100
data first appears in `5489fc7`. This is a local history, so it is consistent evidence and not independent proof.

**Residual risks, not removed by any check:**

- Some validation and test readings were inspected while the cleaning rules were refined.
- The same author (the AI, under the candidate's direction) wrote the simulator, the features and the models, so
  feature design was informed by knowing how faults are simulated.
- Split dates were set knowing the fault schedule, so that each part holds enough faults.
- Validation served for early stopping, settings and thresholds, so validation numbers are optimistic.

## 5. Reproducibility

On 2026-12-20 the project was cloned at commit `c26cf6f` into an empty folder, a new virtual environment was created,
every generated file under `data/`, `models/` and `outputs/` was deleted, and the 22 commands of the README's "Run
everything" block were run in order, unedited. All exited successfully; the final `pytest tests` gave 57 passed.

| Compared with the committed files | Result |
|---|---|
| Raw data (v1, v2, seed 100), cleaned data, quality flags | Byte-identical |
| Feature table (52,416 rows) and scenario subsets | Identical |
| Validation scores, test and seed-100 predictions | Identical |
| Result, per-fault, search and analysis tables | Identical apart from timing columns |
| All 28 operating points (threshold and k) and the validation choice | Identical |
| LSTM model files | Weights identical; the files differ in save time and internal config |
| Comparison report | Differs only in training and prediction times |
| `false_positives_v1_*`, `dataset_checks_v1_first_submission.json` | Not rebuilt: records from earlier code |

An earlier attempt on the same day failed at the notebooks because the run instructions left out
`src/dataset_checks.py`. The instructions were corrected, and the run above is the check of the corrected version.
This shows repeatability on one machine, not on a different computer or operating system.

## 6. Remaining limitations

- 8 training, 3 validation, 3 test and 3 seed-100 faults. One fault is 33 percentage points.
- Synthetic data: faults look as assumed; harmless dips never coincide with degradation.
- Output per load reveals available capacity exactly in the simulator, which real sensors would not.
- No score calibration, walk-forward backtest or per-fault-type model (deferred).
- Tested on one Windows 11 machine, CPU only.
- Not shown: anything about a real chiller. That needs real history with maintenance records of true onsets, several
  seasons and many episodes, a shadow-mode trial, and costs of missed faults and false alerts.

## 7. Where the deliverables are

| Deliverable | Location |
|---|---|
| Report (2 pages) | `docs/report.pdf`, source `docs/report.md` |
| Full model comparison | `docs/model_comparison.md` |
| Setup and run order | `README.md`, `requirements.txt`, `requirements-lock.txt` |
| Code and tests | `src/`, `tests/` |
| Executed notebooks | `notebooks/01` to `04` |
| Raw datasets | `data/raw/v2` (main), `v1` (earlier), `stress100` |
| Cleaned data, features, scenario subsets | `data/processed/`, `data/scenarios/` |
| Generation specification, prompt, settings | `docs/data_generation_spec.md`, `docs/data_generation_prompt.md`, `config/` |
| Models and frozen record | `models/` |
| Prediction files | `outputs/predictions/` |
| Metrics and figures | `outputs/metrics/`, `outputs/figures/` |
| Leakage verification | `docs/G3_verification.md` |
| AI usage note (draft) | `docs/ai_usage_note.md` |
| Walkthrough notes, project summary | `docs/walkthrough_notes.md`, `docs/project_summary.md` |
| Scope and project record | `docs/SCOPE.md`, `docs/project_context.md` |

## 8. Suggested checks for a reviewer

```
pip install -r requirements.txt
pytest tests
python src/evaluate.py test        # scores the saved models; no retraining
python src/evaluate.py stress
```

`git diff --stat g3-freeze -- models data/raw/v2 config` should show no change. The assignment document is not included.
