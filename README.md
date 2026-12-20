# HVAC chiller fault prediction

At each 15-minute reading, score the chance that a new chiller fault begins within the next 14 days, and try to warn at
least 7 days ahead. Random Forest, XGBoost and a small LSTM are compared with simple threshold rules.

**The data is synthetic and the results are weak.** Test average precision is 0.53 to 0.64 against a no-skill 0.46, and
no model is consistently best. See [docs/report.md](docs/report.md) (2 pages, also as
[PDF](docs/report.pdf)) and [docs/model_comparison.md](docs/model_comparison.md).

Confidential: the assignment forbids sharing it or the dataset outside the selection process. Do not publish this
repository.

## Setup

Windows 11, Python 3.12.10, CPU only.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the libraries used; `requirements-lock.txt` records every installed package. scikit-learn stays
at 1.8.0 because Windows Smart App Control blocked a file in 1.10.0.

| Library | Version | Library | Version |
|---|---|---|---|
| numpy | 2.5.5 | xgboost | 3.4.1 |
| pandas | 3.1.2 | tensorflow / keras | 2.22.0 / 3.16.0 |
| scipy | 1.18.1 | shap | 0.54.1 |
| scikit-learn | 1.8.0 | matplotlib | 3.11.2 |

## Run everything, in order

```
python src/generate_data.py                                              # raw data, v2 (seed 42)
python src/generate_data.py --config config/generation_config_v1.json    # earlier version, used by one test
python src/preprocessing.py                                              # data/processed/hvac_clean.csv
python src/features.py                                                   # data/processed/features.csv.gz
python src/train_models.py rf
python src/train_models.py xgb
python src/train_models.py lstm
python src/select_thresholds.py                                          # thresholds on validation, then freeze
python src/verify_g3.py                                                  # leakage and freeze checks, runs the tests
python src/evaluate.py test
python src/generate_data.py --config config/generation_config_stress.json  # seed 100
python src/evaluate.py stress
python src/analyse_errors.py
python src/eda.py                                                        # figures 01 to 15, scenario subsets
python src/dataset_checks.py                                             # numbers that notebook 01 reads
python src/version_compare.py                                            # v1 against v2
python src/cleaning_audit.py --label after                               # good readings removed by cleaning
python src/report_figures.py                                             # figures 16 to 29
python src/model_comparison.py
python src/build_notebooks.py 01 02 03 04
python src/build_report.py                                               # docs/report.pdf (needs Edge or Chrome)
pytest tests
```

Run the steps one at a time. On the development machine, many parallel Python processes ran Windows out of virtual
memory and they died without output.

This order was run from a fresh clone and a new virtual environment on 2026-12-20: data, features, scores and
predictions came out identical to the committed ones (timings differ). The `false_positives_v1_*` tables and
`dataset_checks_v1_first_submission.json` are records from earlier code and are not rebuilt.

`evaluate.py` refuses to run if a frozen file has changed since `select_thresholds.py`. To only score the saved models,
start at `evaluate.py`; rerunning the training steps replaces the frozen record.

## Try a different parameter

```
python src/what_if.py --threshold 0.5 --k 48     # another alert rule
python src/what_if.py --budget 2                 # another false alert budget
python src/what_if.py --horizon 7                # relabel and retrain in memory
```

Nothing is written to disk.

## Where things are

| Path | Contents |
|---|---|
| `data/raw/v2/hvac_raw.csv` | The dataset (18 months). `v1` is the earlier version, `stress100` the seed-100 set |
| `data/metadata/` | Simulator event lists, for checking only; never a model input |
| `data/processed/`, `data/scenarios/` | Cleaned data, features and five scenario subsets; rebuilt by the pipeline, not in Git |
| `config/` | Generator settings |
| `models/` | Nine models (3 families by 3 feature sets), scalers, preprocessing, `frozen.json` |
| `outputs/predictions/` | `test_predictions.csv`, `stress_predictions.csv`, `validation_scores.csv` |
| `outputs/metrics/`, `outputs/figures/` | Result tables and figures |
| `notebooks/` | 01 exploration, 02 features, 03 training, 04 evaluation, all executed |
| `src/`, `tests/` | Code and tests |
| `docs/` | Handover (`handover.md`), report, comparison, specification, generation prompt, AI usage note, walkthrough notes, scope, project record |

## Prediction files

One row per timestamp and model: `timestamp`, `model`, `label` (empty if unknown), `fault`, `scored`, `score` (0 to 1),
`failure_probability_percent`, and for each budget `alert_open_*` and `new_alert_*`.

**`failure_probability_percent` is a risk score, not a calibrated probability.** Its Brier score is worse than a
constant guess.

## How the data was made

A physics-informed simulator in Python (`src/generate_data.py`), written with AI assistance from the prompt in
[docs/data_generation_prompt.md](docs/data_generation_prompt.md) and specified in
[docs/data_generation_spec.md](docs/data_generation_spec.md). The eight sample rows were used for calibration only.

Limits of synthetic data: the faults look the way we assumed they would; the same people wrote the simulator and the
models; output per load reveals available capacity exactly, which real sensors would not; and nothing here shows how
the models would behave on a real chiller.
