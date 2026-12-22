"""P08 (event-weighted training) and P12 (fault-specific detectors) on the development folds, Phase 2 selected features.
   python phase3/src/p08_p12.py A  |  decide
Weights and type labels are built from TRAINING chillers only. Fault types come from the event log, which stands for the
maintenance records an operator would have; no hidden degradation value or disturbance label is used for training.
P08  w_episode  every fault episode carries the same total weight among the positive rows
     w_chiller  every chiller carries the same total weight
     w_type     every fault type carries the same total positive weight
     w_hard     healthy rows that a first pass (3 chiller groups, out of group) scored highest 10 % count 3 times
P12  family     one model, only the columns of the three fault families
     specific_or   one detector per type on its family columns, combined as 1 - prod(1 - p)
     specific_max  same detectors, largest calibrated score"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import p3common as C
import p3run
from phase2 import models

DAY = 96
KINDS = ("rf", "xgb", "lr")
FAMILY = {"mechanical": ("vib",), "heat_transfer": ("cop", "power", "output_per_load", "load"), "cooling": ("supply", "indoor", "cooling_dt", "return_temp")}
CONTEXT = ("outdoor_temp", "humidity", "hour_sin", "hour_cos", "is_weekend")


def fit(kind, variant, X, y, w, chillers, train_chillers, seed=42):
    """Phase 2 settings with an optional sample weight."""
    cfg = C.SELECTION[variant]["best"][kind]
    if kind == "lr":
        return models.make_lr(cfg, seed).fit(X, y, logisticregression__sample_weight=w)
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=cfg.get("trees", 200), max_depth=cfg["depth"], min_samples_leaf=cfg["leaf"], max_features="sqrt",
                                      class_weight="balanced_subsample" if cfg.get("cw") else None, n_jobs=2, random_state=seed).fit(X, y, sample_weight=w)
    import xgboost as xgb
    inner = np.isin(chillers, sorted(train_chillers)[-3:])
    spw = (y[~inner] == 0).sum() / max((y[~inner] == 1).sum(), 1) if cfg.get("cw") else 1.0
    m = xgb.XGBClassifier(n_estimators=cfg.get("trees", 800), learning_rate=cfg["lr"], max_depth=cfg["depth"], min_child_weight=cfg["mcw"], subsample=0.8, colsample_bytree=0.6,
                          reg_lambda=cfg.get("lambda", 5.0), scale_pos_weight=spw, eval_metric="aucpr", early_stopping_rounds=40, n_jobs=2, random_state=seed)
    m.fit(X[~inner], y[~inner], sample_weight=None if w is None else w[~inner], eval_set=[(X[inner], y[inner])], verbose=False)
    return m


def episodes(train, events):
    """For every training row: (episode key or '', fault type or '') of the next onset within 14 days."""
    key = np.full(len(train), "", dtype=object); typ = np.full(len(train), "", dtype=object)
    cids = train["_chiller"].to_numpy(); times = train.index; y = train["_y14"].to_numpy()
    for cid in np.unique(cids):
        rows = np.flatnonzero((cids == cid) & (y == 1))
        for e in events[cid].sort_values("onset", ascending=False).itertuples():      # nearest following onset wins
            m = rows[(times[rows] < e.onset) & (times[rows] >= e.onset - pd.Timedelta(days=14))]
            key[m] = e.event_id; typ[m] = e.type
    return key, typ


def balance(groups, mask):
    """Weights that give every group the same total among `mask` rows, mean 1."""
    w = np.ones(len(groups))
    names, counts = np.unique(groups[mask], return_counts=True)
    target = mask.sum() / len(names)
    for n, c in zip(names, counts):
        w[mask & (groups == n)] = target / c
    return w


def training(fold):
    tr = fold["train"]; keep = ~np.isnan(tr["_y14"].to_numpy())
    return tr[keep], tr.loc[keep, "_y14"].to_numpy().astype(int), tr.loc[keep, "_chiller"].to_numpy()


def predict(model, fold, cols):
    return models.Fitted("tree", cols, model).predict_items(fold["val"])


def weighted_job(variant, kind, mode, events):
    def fn(fold, k):
        cols = p3run.feature_groups(fold)["base"]
        tr, y, ch = training(fold)
        X = tr[cols]
        key, typ = episodes(tr, events)
        if mode == "w_episode":
            w = balance(key, key != "")
        elif mode == "w_chiller":
            w = balance(ch, np.ones(len(ch), bool))
        elif mode == "w_type":
            w = balance(typ, typ != "")
        else:
            order = sorted(set(ch)); score = np.zeros(len(y))
            for g in range(3):
                held = np.isin(ch, order[g::3])
                first = fit(kind, variant, X[~held], y[~held], None, ch[~held], sorted(set(ch[~held])))
                score[held] = first.predict_proba(X[held])[:, 1]
            w = np.ones(len(y))
            neg = y == 0
            w[neg & (score >= np.quantile(score[neg], .9))] = 3.0
        return predict(fit(kind, variant, X, y, w, ch, fold["train_chillers"]), fold, cols)
    return fn


def family_columns(cols, typ):
    name = lambda c: c[2:] if c.startswith("c_") else c
    return [c for c in cols if c in CONTEXT or any(name(c).startswith(p) or f"_{p}" in name(c) for p in FAMILY[typ])]


def family_job(variant, kind):
    def fn(fold, k):
        base = p3run.feature_groups(fold)["base"]
        cols = list(dict.fromkeys(c for t in FAMILY for c in family_columns(base, t)))
        tr, y, ch = training(fold)
        return predict(fit(kind, variant, tr[cols], y, None, ch, fold["train_chillers"]), fold, cols)
    return fn


def specific_job(variant, kind, events):
    """Returns the scores of the three detectors (dict type -> per-item list)."""
    def fn(fold, k):
        base = p3run.feature_groups(fold)["base"]
        tr, y, ch = training(fold)
        _, typ = episodes(tr, events)
        out = {}
        for t in FAMILY:
            cols = family_columns(base, t)
            keep = (y == 0) | (typ == t)                       # rows ahead of OTHER fault types are left out of this detector
            yt = (typ[keep] == t).astype(int)
            out[t] = predict(fit(kind, variant, tr.loc[keep, cols], yt, None, ch[keep], fold["train_chillers"]), fold, cols)
        return out
    return fn


def combine(variant, kind, how):
    parts = []
    for k in C.FOLDS:
        import joblib
        d = joblib.load(p3run.oof_path(variant, f"specific__{kind}") / f"fold{k}.joblib")
        for i in range(len(d["mechanical"])):
            m = np.vstack([d[t][i] for t in FAMILY])
            parts.append(((1 - np.prod(1 - m, axis=0)) if how == "or" else m.max(axis=0)).astype("float32"))
    return parts


def main(variant):
    out = C.out_dir("p12")
    chillers = C.fleet.load_set("development", variant, "P0")
    events = {c: chillers[c]["events"] for c in chillers}
    jobs = {f"{m}__{k}": weighted_job(variant, k, m, events) for m in ("w_episode", "w_chiller", "w_type", "w_hard") for k in KINDS}
    jobs.update({f"family__{k}": family_job(variant, k) for k in KINDS})
    jobs.update({f"specific__{k}": specific_job(variant, k, events) for k in KINDS})
    p3run.run(variant, jobs)
    rows = []
    for k in KINDS:
        rows += p3run.evaluate(variant, f"control__{k}", C.scores(variant, k))
        for name in [n for n in jobs if n.endswith(f"__{k}") and not n.startswith("specific")]:
            rows += p3run.evaluate(variant, name, p3run.load(variant, name))
        for how in ("or", "max"):
            rows += p3run.evaluate(variant, f"specific_{how}__{k}", combine(variant, k, how), probability=(how == "or"))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
        print("scored", k, flush=True)


def decide():
    out = C.out_dir("p12")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB"])
    rows = []
    for name in sorted(set(t.name)):
        s, k = name.split("__")
        if s == "control":
            continue
        detail, kept = p3run.compare(t, f"control__{k}", name)
        rows += [{"experiment": "P12" if s.startswith(("specific", "family")) else "P08", "change": s, "model": k, **d, "kept": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    decide() if sys.argv[1] == "decide" else main(sys.argv[1])
