"""Model fitting/prediction on a fold (src/phase2/fleet.py). Tree/LR models use hourly-subsampled training rows (adjacent 15-min rows
are near duplicates) and score every validation row; the LSTM uses hourly-resampled windows (24/48/72 h) and holds each hourly score for
the next three 15-min rows (causal)."""
import time
import numpy as np, pandas as pd

def _train_xy(fold, cols, h):
    tr = fold["train"]; y = tr[f"_y{h}"].to_numpy(); m = ~np.isnan(y)
    return tr.loc[m, cols], y[m].astype(int), tr.loc[m, "_chiller"].to_numpy()

def make_lr(cfg, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=cfg["C"], max_iter=400, class_weight="balanced" if cfg.get("cw") else None, random_state=seed))

class Fitted:
    """A trained model that can score validation/test items (dicts as built by fleet._assemble)."""
    def __init__(self, kind, cols, model, extra=None):
        self.kind, self.cols, self.model, self.extra = kind, cols, model, extra or {}

    def predict_items(self, items):
        out = []
        for item in items:
            Xv = item["X"].iloc[item["offset"]:][self.cols]
            ok = ~item["is_gap"][item["offset"]:]
            if self.kind == "lstm":
                out.append(self._lstm_item(item)); continue
            s = np.full(len(Xv), np.nan, dtype="float32")
            s[ok] = self.model.predict_proba(Xv[ok])[:, 1]
            out.append(s)
        return out

    def _lstm_item(self, item):
        W, mean, std = self.extra["W"], self.extra["mean"], self.extra["std"]; rel = np.arange(-W + 1, 1)
        Xh = np.nan_to_num((item["X"][self.cols].to_numpy(dtype="float32") - mean) / std).astype("float32")
        rows = np.arange(0, len(Xh), 4); rows = rows[(rows >= (W - 1) * 4) & item["seq_ok"][rows] & ~item["is_gap"][rows]]
        s_full = np.full(len(Xh), np.nan, dtype="float32")
        if len(rows):
            Hh = Xh[::4]; hidx = rows // 4
            sc = np.concatenate([self.model.predict(Hh[hidx[i:i + 4000, None] + rel[None, :]], batch_size=1024, verbose=0)[:, 0] for i in range(0, len(hidx), 4000)])
            for j in range(4):                                          # hold the hourly score for the next three quarter-hours (causal)
                tgt = rows + j; okj = tgt < len(Xh); s_full[tgt[okj]] = sc[okj]
        s_full[item["is_gap"]] = np.nan
        return s_full[item["offset"]:]

    def save(self, path):
        import joblib
        if self.kind == "lstm":
            self.model.save(str(path) + ".keras"); joblib.dump({"kind": "lstm", "cols": self.cols, "extra": self.extra}, str(path) + ".meta.joblib")
        else:
            joblib.dump({"kind": self.kind, "cols": self.cols, "model": self.model}, str(path) + ".joblib")

def load_fitted(path):
    import joblib, os
    if os.path.exists(str(path) + ".joblib"):
        d = joblib.load(str(path) + ".joblib"); return Fitted(d["kind"], d["cols"], d["model"])
    import keras
    d = joblib.load(str(path) + ".meta.joblib"); return Fitted("lstm", d["cols"], keras.models.load_model(str(path) + ".keras"), d["extra"])

def fit_model(kind, cfg, fold, cols, h=14, seed=42, n_jobs=2):
    t0 = time.perf_counter()
    if kind == "lstm":
        return lstm_fit(cfg, fold, cols, h, seed)
    X, y, ch = _train_xy(fold, cols, h)
    if kind == "lr":
        model = make_lr(cfg, seed).fit(X, y)
    elif kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=cfg.get("trees", 200), max_depth=cfg["depth"], min_samples_leaf=cfg["leaf"], max_features="sqrt",
                                       class_weight="balanced_subsample" if cfg.get("cw") else None, n_jobs=n_jobs, random_state=seed).fit(X, y)
    elif kind == "xgb":
        import xgboost as xgb
        inner = np.isin(ch, sorted(fold["train_chillers"])[-3:])
        w = (y[~inner] == 0).sum() / max((y[~inner] == 1).sum(), 1) if cfg.get("cw") else 1.0
        model = xgb.XGBClassifier(n_estimators=cfg.get("trees", 800), learning_rate=cfg["lr"], max_depth=cfg["depth"], min_child_weight=cfg["mcw"], subsample=0.8,
                                  colsample_bytree=0.6, reg_lambda=cfg.get("lambda", 5.0), scale_pos_weight=w, eval_metric="aucpr", early_stopping_rounds=40,
                                  n_jobs=n_jobs, random_state=seed)
        model.fit(X[~inner], y[~inner], eval_set=[(X[inner], y[inner])], verbose=False)
    else:
        raise ValueError(kind)
    return Fitted(kind, cols, model), {"train_s": time.perf_counter() - t0, "n_train": int(len(y)), "pos_share": float(y.mean()),
                                        "best_iteration": int(getattr(model, "best_iteration", -1)) if kind == "xgb" else None}

def fit_predict(kind, cfg, fold, cols, h=14, seed=42, n_jobs=2):
    f, info = fit_model(kind, cfg, fold, cols, h, seed, n_jobs)
    t1 = time.perf_counter(); scores = f.predict_items(fold["val"]); info["predict_s"] = time.perf_counter() - t1
    return scores, info

# ------------------------------------------------------------------ LSTM
LSTM_GROUPS = ("sensor", "physical", "residual", "calendar", "comm_resid")

def lstm_columns(dictionary, cols):
    g = dictionary.set_index("feature")["group"]
    return [c for c in cols if g.get(c) in LSTM_GROUPS]

def lstm_fit(cfg, fold, cols, h, seed):
    import tensorflow as tf, keras
    tf.config.threading.set_intra_op_parallelism_threads(4); tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(seed)
    t0 = time.perf_counter()
    W = cfg["window_h"]; cols = lstm_columns(fold["dictionary"], cols)
    chillers = sorted(fold["train_hourly"])
    mats, ends_all, y_all, c_all = [], [], [], []
    start = 0; tr = fold["train"]
    for c in chillers:
        hourly, seq_ok = fold["train_hourly"][c]
        mats.append(hourly[cols].to_numpy(dtype="float32"))
        part = tr[tr["_chiller"] == c]; pos = part["_pos"].to_numpy() // 4; y = part[f"_y{h}"].to_numpy()
        ok = ~np.isnan(y) & (pos >= W - 1) & seq_ok[pos]
        ends_all.append(start + pos[ok]); y_all.append(y[ok].astype("float32")); c_all.append(np.full(ok.sum(), c))
        start += len(hourly)
    M = np.vstack(mats); mean = np.nanmean(M, axis=0); std = np.nanstd(M, axis=0); std[std == 0] = 1.0
    M = np.nan_to_num((M - mean) / std).astype("float32")
    ends = np.concatenate(ends_all); y = np.concatenate(y_all); cc = np.concatenate(c_all)
    inner = np.isin(cc, chillers[-3:]); rng = np.random.default_rng(seed)
    # frac / all_chillers exist only for the training-coverage comparison (experiments/diagnostics/coverage.py); the defaults are the registered runs
    all_chillers = bool(cfg.get("all_chillers", False))
    tr_idx = np.arange(len(y)) if all_chillers else np.flatnonzero(~inner)
    tr_idx = tr_idx[rng.random(len(tr_idx)) < cfg.get("frac", 0.5)]
    va_idx = np.flatnonzero(inner)[::2]; rel = np.arange(-W + 1, 1)
    class Seq(keras.utils.PyDataset):
        def __init__(self, idx, shuffle):
            super().__init__(); self.idx, self.shuffle = idx.copy(), shuffle
            if shuffle: rng.shuffle(self.idx)
        def __len__(self): return int(np.ceil(len(self.idx) / 512))
        def __getitem__(self, i):
            b = self.idx[i * 512:(i + 1) * 512]; return M[ends[b][:, None] + rel[None, :]], y[b]
        def on_epoch_end(self):
            if self.shuffle: rng.shuffle(self.idx)
    model = keras.Sequential([keras.layers.Input((W, len(cols))), keras.layers.Dropout(cfg["dropout"]), keras.layers.LSTM(cfg["units"]), keras.layers.Dense(1, activation="sigmoid")])
    model.compile(keras.optimizers.Adam(cfg["lr"]), "binary_crossentropy")
    cw = {0: 1.0, 1: float((y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1))} if cfg.get("cw") else None
    hist = model.fit(Seq(tr_idx, True), validation_data=None if all_chillers else Seq(va_idx, False), epochs=cfg.get("epochs", 12), class_weight=cw, verbose=0,
                     callbacks=[] if all_chillers else [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    return Fitted("lstm", cols, model, {"W": W, "mean": mean, "std": std}), {"train_s": time.perf_counter() - t0, "n_train": int(len(tr_idx)), "pos_share": float(y.mean()),
            "epochs_run": len(hist.history["loss"]), "val_loss": [float(v) for v in hist.history.get("val_loss", [])], "train_loss": [float(v) for v in hist.history["loss"]]}
