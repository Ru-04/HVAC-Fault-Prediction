"""Smoke tests: the pinned libraries import and work together (scope decision D3)."""

import numpy as np
import pandas as pd


def _toy_data(rows=600, cols=5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, cols)).astype("float32")
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=rows) > 0).astype(int)
    return X, y


def test_pandas_time_rolling():
    index = pd.date_range("2026-01-01", periods=8, freq="15min")
    mean = pd.Series(np.arange(8.0), index=index).rolling("1h").mean()
    assert mean.iloc[-1] == 5.5  # trailing window: values 4, 5, 6, 7


def test_random_forest_and_plotting(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score

    X, y = _toy_data()
    model = RandomForestClassifier(n_estimators=50, max_depth=4, class_weight="balanced", random_state=42)
    model.fit(X[:400], y[:400])
    assert average_precision_score(y[400:], model.predict_proba(X[400:])[:, 1]) > 0.7

    sns.heatmap(np.corrcoef(X.T))
    plt.savefig(tmp_path / "heatmap.png")
    plt.close()


def test_xgboost_early_stopping_and_shap():
    import shap
    import xgboost as xgb

    X, y = _toy_data()
    model = xgb.XGBClassifier(n_estimators=200, max_depth=3, early_stopping_rounds=10, eval_metric="aucpr", random_state=42)
    model.fit(X[:400], y[:400], eval_set=[(X[400:], y[400:])], verbose=False)

    explanation = shap.TreeExplainer(model)(X[400:420])
    rebuilt = explanation.values.sum(axis=1) + explanation.base_values
    margin = model.predict(X[400:420], output_margin=True)
    np.testing.assert_allclose(rebuilt, margin, atol=1e-3)  # SHAP values add up to the model output


def test_keras_lstm_fit_save_load(tmp_path):
    import keras

    keras.utils.set_random_seed(42)
    X, y = _toy_data()
    sequences = np.stack([X[i - 15 : i + 1] for i in range(15, len(X))])
    targets = y[15:]

    model = keras.Sequential(
        [
            keras.layers.Input(shape=sequences.shape[1:]),
            keras.layers.LSTM(8),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(sequences, targets, epochs=1, batch_size=64, verbose=0)

    path = tmp_path / "lstm.keras"
    model.save(path)
    before = model.predict(sequences[:5], verbose=0)
    after = keras.models.load_model(path).predict(sequences[:5], verbose=0)
    np.testing.assert_allclose(before, after, atol=1e-6)
