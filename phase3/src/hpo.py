"""Brief sections 8 and 9: bounded random search for RF and XGBoost with NESTED selection, Phase 2 features.
   python phase3/src/hpo.py A rf | A xgb | decide
For each outer fold the setting is chosen using only that fold's training chillers: they are split into three groups; each
setting is fitted on two groups and judged on the third (training period only). Criterion, fixed before running:
(average precision + share of faults warned 7 days early at .5 false alerts per chiller-month) / 2.  The winner is refitted on
all training chillers. The Phase 2 setting is always one of the candidates."""
import sys, time
import joblib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
import p3common as C
import p3run
from phase2 import alerts, models

DAY = 96


def candidates(kind, variant, n):
    rng = np.random.default_rng(2026)
    pick = lambda xs: xs[rng.integers(len(xs))]
    out = [dict(C.SELECTION[variant]["best"][kind])]
    while len(out) < n + 1:
        if kind == "rf":
            out.append({"trees": pick([200, 400]), "depth": pick([6, 10, 14, None]), "leaf": pick([50, 200, 500]), "split": pick([2, 1000]),
                        "features": pick(["sqrt", .2, .4]), "cw": pick([True, False]), "samples": pick([None, .5])})
        else:
            out.append({"lr": pick([.01, .03, .1]), "depth": pick([2, 3, 4, 6]), "mcw": pick([1, 5, 20, 50]), "subsample": pick([.6, .8, 1.0]),
                        "colsample": pick([.4, .6, .9]), "lambda": pick([1.0, 5.0, 20.0]), "alpha": pick([0.0, 1.0]), "gamma": pick([0.0, 1.0]), "cw": pick([True, False])})
    return out


def fit(kind, cfg, X, y, chillers):
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=cfg.get("trees", 200), max_depth=cfg["depth"], min_samples_leaf=cfg["leaf"], min_samples_split=cfg.get("split", 2),
                                      max_features=cfg.get("features", "sqrt"), max_samples=cfg.get("samples"),
                                      class_weight="balanced_subsample" if cfg.get("cw") else None, n_jobs=2, random_state=42).fit(X, y)
    import xgboost as xgb
    inner = np.isin(chillers, sorted(set(chillers))[-3:])
    w = (y[~inner] == 0).sum() / max((y[~inner] == 1).sum(), 1) if cfg.get("cw") else 1.0
    m = xgb.XGBClassifier(n_estimators=1200, learning_rate=cfg["lr"], max_depth=cfg["depth"], min_child_weight=cfg["mcw"], subsample=cfg.get("subsample", .8),
                          colsample_bytree=cfg.get("colsample", .6), reg_lambda=cfg.get("lambda", 5.0), reg_alpha=cfg.get("alpha", 0.0), gamma=cfg.get("gamma", 0.0),
                          scale_pos_weight=w, eval_metric="aucpr", early_stopping_rounds=40, n_jobs=2, random_state=42)
    m.fit(X[~inner], y[~inner], eval_set=[(X[inner], y[inner])], verbose=False)
    return m


def prefix_unit(chiller, hourly_score):
    """Alert unit of a training chiller: its contiguous history before the cut, hourly scores held for four rows."""
    lab, scored = chiller["labels"][14]
    s = np.repeat(hourly_score, 4)[: len(lab)].astype("float32"); n = len(s)
    onsets = np.array([o for o in chiller["onsets"][14] if o < n], dtype=int)
    scored = scored[:n].copy(); s[chiller["data"]["is_gap"].to_numpy()[:n]] = np.nan
    u = alerts.make_unit(0, chiller["cid"], s, chiller["fault"][:n], onsets, np.nan_to_num(lab[:n]), scored, 14)
    return u


def alive(pid):
    import subprocess
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def main(variant, kind):
    out = C.out_dir("hpo")
    lock = out / f"running_{variant}_{kind}.pid"          # another process may already be doing this search
    if lock.exists() and alive(int(lock.read_text() or 0)):
        print("another process is already running", variant, kind, "- nothing to do here", flush=True)
        return
    import os
    lock.write_text(str(os.getpid()))
    try:
        search(variant, kind, out)
    finally:
        lock.unlink(missing_ok=True)


def search(variant, kind, out):
    chillers = C.fleet.load_set("development", variant, "P0")
    cands = candidates(kind, variant, 12 if kind == "rf" else 24)
    trace = []
    for k in C.FOLDS:
        done = p3run.oof_path(variant, f"tuned__{kind}") / f"fold{k}.joblib"
        if done.exists():
            continue
        fold = C.fleet.get_fold("development", variant, "P0", k)
        base = p3run.feature_groups(fold)["base"]
        tr = fold["train"]; keep = ~tr["_y14"].isna()
        X, y, ch = tr.loc[keep, base], tr.loc[keep, "_y14"].to_numpy().astype(int), tr.loc[keep, "_chiller"].to_numpy()
        order = [c for c in np.random.default_rng(11).permutation(sorted(set(ch)))]
        groups = [order[i::3] for i in range(3)]
        for i, cfg in enumerate(cands):
            t0 = time.time(); units, ys, ss = [], [], []
            for g in groups:
                held = np.isin(ch, g)
                m = fit(kind, cfg, X[~held], y[~held], ch[~held])
                p = m.predict_proba(X[held])[:, 1]; ys.append(y[held]); ss.append(p)
                for c in g:
                    hourly = fold["train_hourly"][c][0][base]
                    units.append(prefix_unit(chillers[c], m.predict_proba(hourly)[:, 1]))
            ap = AP(np.concatenate(ys), np.concatenate(ss))
            cl, stats, f1 = C.alert_stats(units, n_thr=20)
            j = alerts.select(stats, cl, f1, np.ones(len(units), bool), .5)
            early = C.describe(stats[j])["early_share"] if j is not None else 0.0
            trace.append({"variant": variant, "model": kind, "fold": k, "candidate": i, "is_phase2": i == 0, "ap": ap, "early7": early, "criterion": (ap + early) / 2,
                          "seconds": time.time() - t0, **{f"p_{a}": b for a, b in cfg.items()}})
            print(variant, kind, "fold", k, "candidate", i, f"ap {ap:.3f} early {early:.3f} {trace[-1]['seconds']:.0f}s", flush=True)
            pd.DataFrame(trace).to_csv(out / f"trace_{variant}_{kind}_fold{k}.csv", index=False)
        rows = [r for r in trace if r["fold"] == k]
        best = max(rows, key=lambda r: r["criterion"]); best_ap = max(rows, key=lambda r: r["ap"])
        for name, row in (("tuned", best), ("tuned_ap", best_ap)):
            m = fit(kind, cands[row["candidate"]], X, y, ch)
            joblib.dump(models.Fitted("tree", base, m).predict_items(fold["val"]), p3run.oof_path(variant, f"{name}__{kind}") / f"fold{k}.joblib", compress=3)
        print("fold", k, "chosen", best["candidate"], "(by AP alone:", best_ap["candidate"], ")", flush=True)
    rows = p3run.evaluate(variant, f"control__{kind}", C.scores(variant, kind))
    for name in ("tuned", "tuned_ap"):
        rows += p3run.evaluate(variant, f"{name}__{kind}", p3run.load(variant, f"{name}__{kind}"))
    pd.DataFrame(rows).to_csv(out / f"results_{variant}_{kind}.csv", index=False)
    print("scored", flush=True)


def decide():
    out = C.out_dir("hpo")
    t = pd.concat([pd.read_csv(p) for p in out.glob("results_*.csv")])
    rows = []
    for kind in ("rf", "xgb"):
        for name in ("tuned", "tuned_ap"):
            detail, kept = p3run.compare(t, f"control__{kind}", f"{name}__{kind}")
            rows += [{"experiment": "HPO", "change": name, "model": kind, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    decide() if sys.argv[1] == "decide" else main(sys.argv[1], sys.argv[2])
