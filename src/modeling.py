"""Shared model code: data loading, LSTM sequences, baselines, saving and scoring.

Model development uses `development_data`, which drops every raw row from the test start onwards
before anything is computed, so no test reading can reach training or threshold selection.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dataset import STEPS_PER_DAY, WARMUP, run_lengths, window_count
from features import SHORT, feature_set, prepare
from generate_data import load_config
from preprocessing import load_raw

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SEED = 42
SEQUENCE = 2 * STEPS_PER_DAY        # 48 h
BREAKING_GAP = 4                    # a gap longer than 1 h is not bridged by a sequence
VARIANTS = ["all", "no_ratio", "no_load"]
KINDS = ["rf", "xgb", "lstm"]
NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "lstm": "LSTM"}

LSTM_COLUMNS = [*SHORT.values(), "cooling_dt", "power_per_load", "output_per_load", "cop_dev", "supply_dev",
                "indoor_dev", "vibration_dev", "cop_load_resid", "power_load_resid", "hour_sin", "hour_cos",
                "imputed_24h", "vibration_change_7d", "cop_dev_change_7d", "supply_dev_change_7d"]


def frozen_preprocessing():
    return joblib.load(MODELS / "preprocessing.joblib")


def load(raw, splits):
    """Apply the frozen pipeline to raw readings."""
    data, targets, features, dictionary, _ = prepare(raw, splits, frozen_preprocessing())
    return data, targets, features, dictionary


def development_data():
    """Training and validation only: rows before the test period are all that is read."""
    splits = load_config()["splits"]
    test_start = pd.Timestamp(splits["test"][0])
    raw = load_raw()
    return load(raw[raw["Timestamp"] < test_start], {k: splits[k] for k in ["train", "val"]})


def available(data):
    """Rows every model can score: a reading exists, a week of history, and an unbroken 48 h window."""
    broken = window_count(run_lengths(data["is_gap"]) > BREAKING_GAP, behind=SEQUENCE) > 0
    return ~data["is_gap"].to_numpy() & ~broken & (np.arange(len(data)) >= WARMUP)


def lstm_columns(dictionary, variant):
    allowed = set(feature_set(dictionary, variant))
    return [c for c in LSTM_COLUMNS if c in allowed]


def fit_scaler(features, rows):
    part = features.iloc[rows]      # row positions
    return {"mean": part.mean().astype("float32"), "std": part.std().replace(0, 1).astype("float32")}


def scale(features, columns, scaler):
    """Standardise with training statistics; a missing value becomes the training mean (0)."""
    values = (features[columns] - scaler["mean"][columns]) / scaler["std"][columns]
    return np.nan_to_num(values.to_numpy(dtype="float32"))


def make_sequences(matrix, ends):
    """(len(ends), 192, columns): each sequence ends at, and includes, its target row."""
    ends = np.asarray(ends)
    assert ends.min() >= SEQUENCE - 1
    return matrix[ends[:, None] + np.arange(-SEQUENCE + 1, 1)[None, :]]


def artifact(kind, variant):
    extension = {"rf": "joblib", "xgb": "json", "lstm": "keras"}[kind]
    return MODELS / f"{kind}_{variant}.{extension}"


def info(kind):
    return json.loads((MODELS / f"{kind}_info.json").read_text())


def load_model(kind, variant):
    path = artifact(kind, variant)
    if kind == "rf":
        return joblib.load(path)
    if kind == "xgb":
        import xgboost as xgb
        model = xgb.XGBClassifier()
        model.load_model(path)
        return model
    import keras
    return keras.models.load_model(path), joblib.load(MODELS / f"lstm_{variant}_scaler.joblib")


def predict(kind, model, columns, features, rows):
    """Risk score for every row; NaN where `rows` is False."""
    score = np.full(len(features), np.nan)
    index = np.flatnonzero(rows)
    if kind in ("rf", "xgb"):
        score[index] = model.predict_proba(features.iloc[index][columns])[:, 1]
    else:
        network, scaler = model
        matrix = scale(features, columns, scaler)
        for chunk in np.array_split(index, max(1, len(index) // 2000)):
            score[chunk] = network.predict(make_sequences(matrix, chunk), batch_size=512, verbose=0)[:, 0]
    return score


def baseline_scores(data, rows):
    """Simple rules to beat. Higher means more risk; all use a trailing 24 h mean."""
    mean = lambda column: data[column].rolling(STEPS_PER_DAY, min_periods=48).mean()
    output_per_load = (data["COP"] * data["Power_kW"] / data["Chiller_Load_%"]) \
        .rolling(STEPS_PER_DAY, min_periods=48).mean()
    scores = {
        "vibration threshold": mean("Vibration_mm_s"),
        "COP threshold": -mean("COP"),
        "supply temperature threshold": mean("Supply_Air_Temp_C"),
        "output per load threshold": -output_per_load,
        "always alert": pd.Series(1.0, index=data.index),
    }
    return {name: np.where(rows, value.to_numpy(dtype=float), np.nan) for name, value in scores.items()}
