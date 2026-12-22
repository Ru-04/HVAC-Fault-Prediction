"""P10 (LSTM inputs) and P11 (history length, architecture, training) on the development folds.
   python phase3/src/p10_lstm.py A L01 L03 ... [--seed 43]  |  decide
Phase 2 recipe unless stated: hourly samples of the 15-min series, 50 % of the training sequences, early stopping on three held-out
training chillers, class weight, one LSTM layer of 16 units, batch 512, Adam 0.003, 12 epochs, seed 42.
Every configuration scores every non-gap row (gap hours inside a window are zero after standardization), so all LSTM runs are
compared on the same rows. Training sequences come from training chillers before the cut only; evaluation chillers are disjoint.

 name  inputs        history            one change from
 L01   raw9          24 h               (control of this code; "LSTM-A")
 L02   physical      24 h               L01: physical differentials and residuals added
 L03   engineered    24 h               L01: the 53 features the trees use added ("LSTM-B")
 L04   reduced       24 h               L01: 6 commissioning residuals + 4 key sensors instead
 C48   engineered    48 h               L03 ("LSTM-C")
 D72   engineered    72 h               L03 ("LSTM-D")
 E7d   engineered    7 days             L03 ("LSTM-E")
 MR    engineered    24 h at 15 min + 7 days hourly + 30 days daily mean and spread, three branches
 U32 / TWO / DROP / SLOW / CLIP / FOCAL / EVENT / B128 : L03 with 32 units / two layers / dropout .3 / Adam .001 /
       gradient clipping / focal loss / event-balanced sampling / batch 128"""
import sys, time
if __name__ == "__main__":
    import tensorflow, keras  # noqa: F401,E401
import numpy as np, pandas as pd
import p3common as C
import p3run
from phase2 import models

BASE = {"inputs": "engineered", "W": 24, "units": 16, "layers": 1, "dropout": 0.0, "lr": .003, "batch": 512, "clip": None, "loss": "bce", "sampling": "random", "multi": False}
CONFIGS = {"L01": {"inputs": "raw9"}, "L02": {"inputs": "physical"}, "L03": {}, "L04": {"inputs": "reduced"}, "C48": {"W": 48}, "D72": {"W": 72}, "E7d": {"W": 168},
           "MR": {"multi": True, "W": 720}, "U32": {"units": 32}, "TWO": {"layers": 2}, "DROP": {"dropout": .3}, "SLOW": {"lr": .001}, "CLIP": {"clip": 1.0},
           "FOCAL": {"loss": "focal"}, "EVENT": {"sampling": "event"}, "B128": {"batch": 128}}
CONFIGS = {k: {**BASE, **v} for k, v in CONFIGS.items()}


def columns(fold, which):
    d = fold["dictionary"]; group = d.set_index("feature")["group"]
    g = p3run.feature_groups(fold)
    raw9 = models.lstm_columns(d, g["base"])          # exactly what the Phase 2 LSTM received
    if which == "raw9":
        return raw9
    if which == "physical":
        return list(dict.fromkeys(raw9 + [c for c in d.feature if group[c] in ("physical", "residual", "comm_resid")]))
    if which == "engineered":
        return list(dict.fromkeys(raw9 + g["base"]))
    return list(dict.fromkeys([c for c in d.feature if group[c] == "comm_resid"] + ["vibration", "cop", "supply_temp", "indoor_temp"]))


class Store:
    """Standardized arrays of several chillers laid end to end, at hourly and (for MR) 15-min and daily resolution."""
    def __init__(self, frames, mean, std, cfg):
        self.cfg = cfg
        z = lambda a: np.nan_to_num((a - mean) / std).astype("float32")
        self.hour = np.vstack([z(f.to_numpy("float32")[::4]) for f in frames])
        if cfg["multi"]:
            self.quarter = np.vstack([z(f.to_numpy("float32")) for f in frames])
            daily = []
            for f in frames:
                h = pd.DataFrame(z(f.to_numpy("float32")[::4]))
                # trailing 24 h mean and spread, read every 24 h back from the current hour
                daily.append(np.hstack([h.rolling(24, min_periods=1).mean().to_numpy("float32"), h.rolling(24, min_periods=2).std().fillna(0).to_numpy("float32")]))
            self.daily = np.vstack(daily)

    def batch(self, ends):
        """ends: positions in the hourly stack."""
        cfg = self.cfg
        if not cfg["multi"]:
            return self.hour[ends[:, None] + np.arange(-cfg["W"] + 1, 1)[None, :]]
        q = self.quarter[(ends * 4)[:, None] + np.arange(-95, 1)[None, :]]
        h = self.hour[ends[:, None] + np.arange(-167, 1)[None, :]]
        d = self.daily[ends[:, None] + (np.arange(-29, 1) * 24)[None, :]]
        return (q, h, d)


def build(n, cfg):
    import keras
    def stack(x):
        for i in range(cfg["layers"]):
            x = keras.layers.LSTM(cfg["units"], return_sequences=i < cfg["layers"] - 1)(x)
        return x
    if cfg["multi"]:
        inputs = [keras.layers.Input((96, n)), keras.layers.Input((168, n)), keras.layers.Input((30, 2 * n))]
        x = keras.layers.Concatenate()([stack(i) for i in inputs])
    else:
        inputs = keras.layers.Input((cfg["W"], n))
        x = stack(keras.layers.Dropout(cfg["dropout"])(inputs))
    return keras.Model(inputs, keras.layers.Dense(1, activation="sigmoid")(x))


def job(variant, name, seed=42):
    cfg = CONFIGS[name]

    def fn(fold, k):
        import keras
        keras.utils.set_random_seed(seed)
        cols = columns(fold, cfg["inputs"])
        tr = fold["train"]; chillers = sorted(fold["train_hourly"])
        frames = [fold["train_hourly"][c][0][cols] for c in chillers]           # already hourly and contiguous
        M = np.vstack([f.to_numpy("float32") for f in frames])
        mean = np.nanmean(M, axis=0); std = np.nanstd(M, axis=0); std[std == 0] = 1.0
        # the 15-min rows of exactly the hours in the training history (a prefix that ends before the cut)
        store = Store([fold["full"][c][cols].iloc[: len(f) * 4] for c, f in zip(chillers, frames)], mean, std, cfg)
        need = cfg["W"] - 1
        ends, ys, cs, ev, start = [], [], [], [], 0
        for c, f in zip(chillers, frames):
            part = tr[tr["_chiller"] == c]; pos = part["_pos"].to_numpy() // 4; y = part["_y14"].to_numpy()
            ok = ~np.isnan(y) & (pos >= need)
            ends.append(start + pos[ok]); ys.append(y[ok].astype("float32")); cs.append(np.full(ok.sum(), c))
            times = part.index[ok]; key = np.full(ok.sum(), "", dtype=object)
            for e in fold["events"][c].sort_values("onset", ascending=False).itertuples():
                key[(ys[-1] == 1) & (times < e.onset) & (times >= e.onset - pd.Timedelta(days=14))] = e.event_id
            ev.append(key)
            start += len(fold["full"][c].iloc[: len(f) * 4]) // 4
        ends, y, cc, ev = np.concatenate(ends), np.concatenate(ys), np.concatenate(cs), np.concatenate(ev)
        inner = np.isin(cc, chillers[-3:]); rng = np.random.default_rng(seed)
        pool = np.flatnonzero(~inner)
        tr_idx = pool[rng.random(len(pool)) < .5]
        va_idx = np.flatnonzero(inner)[::2]
        if cfg["sampling"] == "event":      # same number of positive sequences from every episode
            pos = pool[y[pool] == 1]; neg = tr_idx[y[tr_idx] == 0]
            keys = np.unique(ev[pos]); per = max(int((y[tr_idx] == 1).sum() / max(len(keys), 1)), 1)
            tr_idx = np.concatenate([neg] + [rng.choice(pos[ev[pos] == q], per, replace=True) for q in keys])
        size = cfg["batch"]

        class Seq(keras.utils.PyDataset):
            def __init__(self, idx, shuffle):
                super().__init__(); self.idx, self.shuffle = idx.copy(), shuffle
                if shuffle: rng.shuffle(self.idx)
            def __len__(self): return int(np.ceil(len(self.idx) / size))
            def __getitem__(self, i):
                b = self.idx[i * size:(i + 1) * size]; return store.batch(ends[b]), y[b]
            def on_epoch_end(self):
                if self.shuffle: rng.shuffle(self.idx)

        model = build(len(cols), cfg)
        loss = keras.losses.BinaryFocalCrossentropy(gamma=2.0) if cfg["loss"] == "focal" else "binary_crossentropy"
        model.compile(keras.optimizers.Adam(cfg["lr"], clipnorm=cfg["clip"]), loss)
        cw = {0: 1.0, 1: float((y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1))}
        t0 = time.time()
        hist = model.fit(Seq(tr_idx, True), validation_data=Seq(va_idx, False), epochs=12, class_weight=cw, verbose=0,
                         callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
        info = {"config": name, "variant": variant, "fold": k, "seed": seed, "train_s": time.time() - t0, "epochs": len(hist.history["loss"]), "features": len(cols),
                "parameters": int(model.count_params()), "train_loss": hist.history["loss"], "val_loss": hist.history["val_loss"]}
        print(name, "fold", k, f"trained {info['train_s']:.0f}s epochs {info['epochs']} features {len(cols)}", flush=True)
        out = []
        for it in fold["val"]:
            X = fold["full"][it["cid"]][cols]
            one = Store([X], mean, std, cfg)
            gap = X.isna().all(axis=1).to_numpy()
            rows = np.arange(it["start_pos"] - it["start_pos"] % 4, len(X), 4)
            rows = rows[rows >= (cfg["W"] - 1) * 4]
            rows = rows[~gap[rows]]
            s = np.full(len(X), np.nan, dtype="float32")
            for i in range(0, len(rows), 1000):
                r = rows[i:i + 1000]
                p = model.predict_on_batch(one.batch(r // 4))[:, 0]
                for j in range(4):                                   # hold the hourly score for the next three quarter-hours (causal)
                    tgt = r + j; ok = tgt < len(X); s[tgt[ok]] = p[ok]
            s[gap] = np.nan
            out.append(s[it["start_pos"]:])
        joblib_info = p3run.oof_path(variant, f"{name}__lstm{'' if seed == 42 else seed}") / f"info{k}.json"
        joblib_info.write_text(__import__("json").dumps(info))
        return out
    return fn


def run(variant, names, seed=42):
    """Like p3run.run, but each fold also carries the complete feature series and event log of its chillers."""
    from phase2 import feats
    import joblib
    suffix = "" if seed == 42 else str(seed)
    jobs = {f"{n}__lstm{suffix}": job(variant, n, seed) for n in names}
    chillers = C.fleet.load_set("development", variant, "P0")
    for k in C.FOLDS:
        todo = [n for n in jobs if not (p3run.oof_path(variant, n) / f"fold{k}.joblib").exists()]
        if not todo:
            continue
        fold = C.fleet.get_fold("development", variant, "P0", k)
        fold["full"] = {c: feats.build(chillers[c]["data"], fold["params"])[0].astype("float32") for c in chillers}
        fold["events"] = {c: chillers[c]["events"] for c in chillers}
        for n in todo:
            joblib.dump(jobs[n](fold, k), p3run.oof_path(variant, n) / f"fold{k}.joblib", compress=3)
    return list(jobs)


def score(variant):
    out = C.out_dir("p10")
    rows = p3run.evaluate(variant, "control__lstm", C.scores(variant, "lstm"))
    base = C.out_dir("oof") / variant
    for d in sorted(base.glob("*__lstm*")):
        if all((d / f"fold{k}.joblib").exists() for k in C.FOLDS):
            rows += p3run.evaluate(variant, d.name, p3run.load(variant, d.name))
    pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
    print("scored", variant, flush=True)


def decide():
    out = C.out_dir("p10")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB" if (out / f"results_{v}.csv").exists()])
    rows = []
    both = [n for n in set(t.name) if set(t[t.name == n].variant) == {"A", "B"} and n not in ("control__lstm", "L01__lstm")]
    for name in sorted(both):
        detail, kept = p3run.compare(t, "L01__lstm", name)
        rows += [{"config": name, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "decide":
        decide()
    else:
        args = sys.argv[2:]
        seed = 42
        if "--seed" in args:
            i = args.index("--seed"); seed = int(args[i + 1]); args = args[:i] + args[i + 2:]
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(6); tf.config.threading.set_inter_op_parallelism_threads(2)
        run(sys.argv[1], args, seed)
        score(sys.argv[1])
