"""P13 (two-stage) and the supervised + anomaly-detector combination, development folds, no simulator stage labels.
   python phase3/src/p13_two_stage.py A | decide
Stage 1: an anomaly detector fitted on the fold's training rows labelled healthy (no onset within 14 d): Mahalanobis distance and
isolation forest on each chiller's own residuals (24 h means: commissioning baseline and own-recent baseline).
Stage 2: persistence, recovery and excursion features of that anomaly score, plus the Phase 2 features.
  anomaly_only     the stage 1 score alone (unsupervised baseline)
  anomaly_feature  one classifier: Phase 2 features + stage 2 features
  two_stage        classifier trained and applied only where stage 1 says abnormal (above the healthy 70th percentile);
                   elsewhere the score is the training share of positives among normal rows"""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
import p3common as C
import p3run, p3features
import features as F
from phase2 import models

DAY = 96
KINDS = ("rf", "xgb")


def raw_inputs(fold_cols, X):
    return X[fold_cols]


def anomaly_columns(cols):
    return [c for c in cols if (c.startswith("c_") and c.endswith("_mean_24h")) or (c.startswith("r_") and c.endswith("_24h"))]


def stage_features(a, q):
    """Trailing descriptions of the anomaly score (15-min series). q = healthy 70th and 95th percentile."""
    s = pd.Series(a)
    out = {"a_now": s, "a_24h": F.rolling(s, 1).mean(), "a_72h": F.rolling(s, 3).mean(), "a_7d": F.rolling(s, 7).mean(),
           "a_share_7d": F.rolling((s > q[0]).astype(float).where(s.notna()), 7).mean(), "a_share_high_7d": F.rolling((s > q[1]).astype(float).where(s.notna()), 7).mean()}
    run = (s > q[0]).astype(int); grp = (run == 0).cumsum()
    out["a_hours_abnormal"] = np.minimum(run.groupby(grp).cumsum() / 4.0, 336.0)
    out["a_drop_from_7d_peak"] = s.rolling(7 * DAY, min_periods=DAY).max() - F.rolling(s, .25).mean()      # recovery: how far it has come back down
    starts = ((run == 1) & (run.shift(1) == 0)).astype(float)
    out["a_excursions_14d"] = starts.rolling(14 * DAY, min_periods=DAY).sum()
    return pd.DataFrame(out).astype("float32")


def one_fold(variant, k, extra):
    fold = p3features.augment(C.fleet.get_fold("development", variant, "P0", k), extra)
    base = p3run.feature_groups(fold)["base"]
    cols = anomaly_columns(fold["train"].columns)
    tr = fold["train"]; y = tr["_y14"].to_numpy()
    healthy = tr.loc[y == 0, cols].astype("float32")
    med = healthy.median(); spread = (healthy - med).abs().median().replace(0, 1.0) * 1.4826
    norm = lambda X: ((X[cols] - med) / spread).clip(-20, 20).fillna(0.0).to_numpy("float32")
    H = norm(healthy)
    cov = LedoitWolf().fit(H)
    iso = IsolationForest(n_estimators=200, max_samples=4096, random_state=42, n_jobs=2).fit(H)
    ref_m, ref_i = np.sort(np.sqrt(cov.mahalanobis(H))), np.sort(-iso.score_samples(H))

    def anomaly(X):
        Z = norm(X)
        return (np.searchsorted(ref_m, np.sqrt(cov.mahalanobis(Z))) / len(ref_m) + np.searchsorted(ref_i, -iso.score_samples(Z)) / len(ref_i)) / 2

    q = np.quantile(anomaly(healthy), [.70, .95])
    chillers = C.fleet.load_set("development", variant, "P0")
    from phase2 import feats
    series = {}
    for cid, ch in chillers.items():                              # full series per chiller, with this fold's reference parameters
        X = pd.concat([feats.build(ch["data"], fold["params"])[0], extra[cid]], axis=1)
        a = anomaly(X).astype("float32"); a[ch["data"]["is_gap"].to_numpy()] = np.nan
        series[cid] = stage_features(a, q)
    train = pd.concat([pd.concat([g[base], series[c].iloc[g["_pos"].to_numpy()].set_axis(g.index)], axis=1) for c, g in tr.groupby("_chiller", sort=False)])
    train["_y"] = np.concatenate([g["_y14"].to_numpy() for _, g in tr.groupby("_chiller", sort=False)])
    train["_c"] = np.concatenate([g["_chiller"].to_numpy() for _, g in tr.groupby("_chiller", sort=False)])
    items = [pd.concat([it["X"][base].iloc[it["offset"]:], series[it["cid"]].iloc[it["start_pos"]:].set_axis(it["X"].index[it["offset"]:])], axis=1) for it in fold["val"]]
    stage_cols = list(series[next(iter(series))].columns)
    train = train[~train["_y"].isna()]
    out = {"anomaly_only__rf": [np.where(it["is_gap"][it["offset"]:], np.nan, V["a_now"].to_numpy()).astype("float32") for it, V in zip(fold["val"], items)]}
    out["anomaly_only__xgb"] = out["anomaly_only__rf"]
    for kind in KINDS:
        cfg = C.SELECTION[variant]["best"][kind]
        for name in ("anomaly_feature", "two_stage"):
            sub = train if name == "anomaly_feature" else train[train["a_now"] > q[0]]
            f = {"train": sub.rename(columns={"_y": "_y14", "_c": "_chiller"}), "train_chillers": fold["train_chillers"]}
            model, _ = models.fit_model(kind, cfg, f, base + stage_cols, h=14, seed=42, n_jobs=2)
            floor = float(train.loc[train["a_now"] <= q[0], "_y"].mean())
            scores = []
            for it, V in zip(fold["val"], items):
                p = model.model.predict_proba(V[base + stage_cols])[:, 1].astype("float32")
                if name == "two_stage":
                    p = np.where(V["a_now"].to_numpy() > q[0], p, floor).astype("float32")
                p[it["is_gap"][it["offset"]:]] = np.nan
                scores.append(p)
            out[f"{name}__{kind}"] = scores
    return out


def main(variant):
    out = C.out_dir("p13")
    chillers = C.fleet.load_set("development", variant, "P0")
    extra = p3features.extras("development", variant, chillers)
    names = [f"{n}__{k}" for n in ("anomaly_only", "anomaly_feature", "two_stage") for k in KINDS]
    for k in C.FOLDS:
        if all((p3run.oof_path(variant, n) / f"fold{k}.joblib").exists() for n in names):
            continue
        res = one_fold(variant, k, extra)
        for n in names:
            joblib.dump(res[n], p3run.oof_path(variant, n) / f"fold{k}.joblib", compress=3)
        print(variant, "fold", k, "done", flush=True)
    rows = []
    for kind in KINDS:
        rows += p3run.evaluate(variant, f"control__{kind}", C.scores(variant, kind))
        for n in ("anomaly_only", "anomaly_feature", "two_stage"):
            rows += p3run.evaluate(variant, f"{n}__{kind}", p3run.load(variant, f"{n}__{kind}"), probability=(n != "anomaly_only"))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
    print("scored", flush=True)


def decide():
    out = C.out_dir("p13")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB"])
    rows = []
    for n in ("anomaly_only", "anomaly_feature", "two_stage"):
        for k in KINDS:
            detail, kept = p3run.compare(t, f"control__{k}", f"{n}__{k}")
            rows += [{"experiment": "P13", "change": n, "model": k, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    decide() if sys.argv[1] == "decide" else main(sys.argv[1])
