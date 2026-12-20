"""Train one model family (milestone M5). Validation picks the configuration; test is never read.

    python src/train_models.py rf      # also: xgb, lstm

The small search runs on all features. The two ablation variants are then trained with the chosen
settings, not tuned again.
"""

import json
import sys
import time
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from features import feature_set
from modeling import (MODELS, ROOT, SEED, SEQUENCE, VARIANTS, artifact, available, development_data, fit_scaler,
                      lstm_columns, make_sequences, predict, scale)

GRIDS = {
    "rf": {"max_depth": [6, 10], "min_samples_leaf": [50, 200], "class_weight": [None, "balanced_subsample"]},
    "xgb": {"max_depth": [3, 5], "min_child_weight": [5, 50], "weighted": [False, True]},
    "lstm": {"units": [16, 32], "weighted": [False, True]},
}
TRAIN_STRIDE = 4        # LSTM: one training sequence per hour; neighbours overlap by 99%


def fit_rf(settings, data, columns):
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=6, random_state=SEED, **settings)
    model.fit(data["features"].iloc[data["train"]][columns], data["y"][data["train"]])
    return model, {}


def fit_xgb(settings, data, columns):
    import xgboost as xgb

    y_train = data["y"][data["train"]]
    positive_weight = (y_train == 0).sum() / (y_train == 1).sum() if settings["weighted"] else 1.0
    model = xgb.XGBClassifier(
        n_estimators=1500, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0,
        max_depth=settings["max_depth"], min_child_weight=settings["min_child_weight"],
        scale_pos_weight=positive_weight, eval_metric="aucpr", early_stopping_rounds=100, n_jobs=4, random_state=SEED)
    model.fit(data["features"].iloc[data["train"]][columns], y_train,
              eval_set=[(data["features"].iloc[data["val"]][columns], data["y"][data["val"]])], verbose=False)
    return model, {"best_iteration": int(model.best_iteration), "scale_pos_weight": round(float(positive_weight), 3)}


def fit_lstm(settings, data, columns):
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(SEED)
    scaler = fit_scaler(data["features"][columns], data["train"])
    matrix = scale(data["features"], columns, scaler)
    train = data["train"][data["train"] >= SEQUENCE - 1]
    train = train[::TRAIN_STRIDE]
    val = data["val"][::TRAIN_STRIDE]
    y = data["y"]
    weights = None
    if settings["weighted"]:
        share = y[train].mean()
        weights = {0: 0.5 / (1 - share), 1: 0.5 / share}

    model = keras.Sequential([
        keras.layers.Input(shape=(SEQUENCE, len(columns))),
        keras.layers.LSTM(settings["units"]),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    stop = keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=5, restore_best_weights=True)
    history = model.fit(make_sequences(matrix, train), y[train], batch_size=128, epochs=25, shuffle=True,
                        validation_data=(make_sequences(matrix, val), y[val]), class_weight=weights,
                        callbacks=[stop], verbose=2)
    curves = {k: [round(float(v), 5) for v in values] for k, values in history.history.items()}
    return (model, scaler), {"epochs": len(curves["loss"]), "best_epoch": int(stop.best_epoch) + 1,
                             "history": curves, "training_sequences": int(len(train))}


FIT = {"rf": fit_rf, "xgb": fit_xgb, "lstm": fit_lstm}


def save(kind, variant, model):
    path = artifact(kind, variant)
    if kind == "rf":
        joblib.dump(model, path, compress=3)
    elif kind == "xgb":
        model.save_model(path)
    else:
        model[0].save(path)
        joblib.dump(model[1], MODELS / f"lstm_{variant}_scaler.joblib")


def main(kind):
    if kind == "lstm":
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(6)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.experimental.enable_op_determinism()

    frame, targets, features, dictionary = development_data()
    usable = available(frame)
    scored = targets["scored"].to_numpy()
    data = {
        "features": features,
        "y": np.nan_to_num(targets["label"].to_numpy()).astype(int),
        "train": np.flatnonzero((targets["split"] == "train").to_numpy() & scored),
        "val": np.flatnonzero((targets["split"] == "val").to_numpy() & scored & usable),
    }
    columns_of = (lambda v: lstm_columns(dictionary, v)) if kind == "lstm" else (lambda v: feature_set(dictionary, v))
    if kind == "lstm":      # sequences must not cross a long gap
        data["train"] = data["train"][usable[data["train"]]]

    def run(settings, variant):
        columns = columns_of(variant)
        start = time.perf_counter()
        model, extra = FIT[kind](settings, data, columns)
        seconds = time.perf_counter() - start
        rows = np.zeros(len(features), dtype=bool)
        rows[data["val"]] = True
        score = predict(kind, model, columns, features, rows)
        ap = float(average_precision_score(data["y"][data["val"]], score[data["val"]]))
        return model, {"settings": settings, "features": columns, "validation_average_precision": ap,
                       "train_seconds": round(seconds, 2), **extra}

    search, best = [], None
    for values in product(*GRIDS[kind].values()):
        settings = dict(zip(GRIDS[kind], values))
        model, result = run(settings, "all")
        search.append({**settings, "validation_average_precision": result["validation_average_precision"],
                       "train_seconds": result["train_seconds"],
                       **{k: result[k] for k in ["best_iteration", "best_epoch", "epochs"] if k in result}})
        print(search[-1], flush=True)
        if best is None or result["validation_average_precision"] > best[1]["validation_average_precision"]:
            best = (model, result)

    positive_share = float(data["y"][data["val"]].mean())
    record = {"kind": kind, "seed": SEED, "validation_positive_share": positive_share,
              "training_rows": int(len(data["train"])), "validation_rows": int(len(data["val"])), "variants": {}}
    MODELS.mkdir(exist_ok=True)
    save(kind, "all", best[0])
    record["variants"]["all"] = best[1]
    for variant in VARIANTS[1:]:
        model, result = run(best[1]["settings"], variant)
        save(kind, variant, model)
        record["variants"][variant] = result
        print(variant, round(result["validation_average_precision"], 4), flush=True)

    (MODELS / f"{kind}_info.json").write_text(json.dumps(record, indent=1))
    pd.DataFrame(search).to_csv(ROOT / "outputs" / "metrics" / f"search_{kind}.csv", index=False, lineterminator="\n")
    print("chosen", best[1]["settings"], "val AP", round(best[1]["validation_average_precision"], 4),
          "no-skill", round(positive_share, 4))


if __name__ == "__main__":
    main(sys.argv[1])
