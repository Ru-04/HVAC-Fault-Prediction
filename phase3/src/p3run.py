"""Out-of-fold runner and scorer shared by the Phase 3 experiments (development folds only)."""
import json, time
import joblib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
import p3common as C
import p3features, p3long
from phase2 import alerts, feats, models

BUDGETS = (.25, .5, 1.0)


def folds_with_extras(variant):
    chillers = C.fleet.load_set("development", variant, "P0")
    extra = p3long.extras_all("development", variant, chillers)
    for k in C.FOLDS:
        yield k, p3features.augment(C.fleet.get_fold("development", variant, "P0", k), extra)


def feature_groups(fold):
    """Named column lists available in an augmented fold."""
    s = feats.feature_sets(fold["dictionary"])
    cols = fold["train"].columns
    g = {"raw": s["F1_raw"], "base": s["F3_historical"], "comm": [c for c in s["F8_enhanced"] if c.startswith("c_") and c not in s["F3_historical"]],
         "recent": [c for c in cols if c.startswith("r_")], "degradation": [c for c in cols if c.startswith("d_")], "history": [c for c in cols if c.startswith("h_")],
         "history_basic": [c for c in cols if c in ("h_days_since_repair", "h_faults_so_far", "h_last_fault_days")],
         "calendar": ["hour_sin", "hour_cos", "is_weekend"],
         "long": [c for c in cols if c.startswith("l_")]}
    for tag, key in (("level", ("_m14", "_m30", "_short_long")), ("variab", ("_sd14", "_max14")), ("trend", ("_slope14", "_chg7")), ("agree", ("l_n_above1", "l_top3", "l_pct_"))):
        g["long_" + tag] = [c for c in g["long"] if any(k in c for k in key)]
    sel_sig = ("vib_level", "vib_variability", "supply_warm", "indoor_warm", "efficiency_loss")      # signals with an early (>7 day) precursor in the pattern analysis
    g["long_sel"] = [c for c in g["long"] if any(f"l_{n}_" in c for n in sel_sig) and any(k in c for k in ("_m14", "_sd14", "_slope14", "_short_long"))] + [c for c in g["long"] if c in ("l_n_above1", "l_top3")]
    g["long_dt"] = [c for c in g["long"] if "dt_resid" in c or "_dt_" in c]
    return g


def oof_path(variant, name):
    d = C.out_dir("oof") / variant / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(variant, jobs, seed=42):
    """jobs: {name: fn(fold, k) -> list of score arrays aligned with fold['val']}. Saved per fold; finished folds are skipped."""
    todo = [n for n in jobs if not all((oof_path(variant, n) / f"fold{k}.joblib").exists() for k in C.FOLDS)]
    if not todo:
        return
    for k, fold in folds_with_extras(variant):
        for name in todo:
            p = oof_path(variant, name) / f"fold{k}.joblib"
            if p.exists():
                continue
            t = time.time()
            joblib.dump(jobs[name](fold, k), p, compress=3)
            print(variant, name, "fold", k, f"{time.time() - t:.0f}s", flush=True)


def load(variant, name):
    out = []
    for k in C.FOLDS:
        out += joblib.load(oof_path(variant, name) / f"fold{k}.joblib")
    return out


def calibrate(rs, folds):
    """Sigmoid calibration fitted on the other folds (does not change the ranking within a fold)."""
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    out = [None] * len(rs)
    for k in C.FOLDS:
        tr = np.flatnonzero(folds != k)
        y = np.concatenate([rs[i][0] for i in tr]); s = np.concatenate([rs[i][1] for i in tr])
        clf = LogisticRegression(C=1e6, max_iter=300).fit(logit(s)[:, None], y)
        for i in np.flatnonzero(folds == k):
            out[i] = clf.predict_proba(logit(rs[i][1])[:, None])[:, 1]
    return out


def ece(y, p, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[e == b].mean() - p[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any()))


def evaluate(variant, name, scores, h=14, probability=True):
    """One summary row per budget: row metrics (fold means and pooled) and nested alert results."""
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    rs = C.rows(variant, scores, h)
    us = C.units(variant, scores, h)
    y = np.concatenate([r[0] for r in rs]); s = np.concatenate([r[1] for r in rs])
    fold_m = []
    for k in C.FOLDS:
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        yt = np.concatenate([rs[i][0] for i in tr]); st = np.concatenate([rs[i][1] for i in tr])
        from sklearn.metrics import precision_recall_curve
        pr, rc, th = precision_recall_curve(yt, st)
        t = th[int(np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-12))[:-1]))]
        ye = np.concatenate([rs[i][0] for i in te]); se = np.concatenate([rs[i][1] for i in te]); p = se >= t
        tp, fp, fn, tn = int((p & (ye == 1)).sum()), int((p & (ye == 0)).sum()), int((~p & (ye == 1)).sum()), int((~p & (ye == 0)).sum())
        fold_m.append({"ap": AP(ye, se), "auc": roc_auc_score(ye, se), "prevalence": ye.mean(), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                       "f1": 2 * tp / max(2 * tp + fp + fn, 1), "accuracy": (tp + tn) / len(ye), "balanced_accuracy": (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2,
                       "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    base = {"variant": variant, "name": name, "h": h, "rows": len(y), "prevalence": float(y.mean()), "ap_pooled": AP(y, s), "auc_pooled": roc_auc_score(y, s),
            **{f"{k_}": float(np.mean([f[k_] for f in fold_m])) for k_ in ("ap", "auc", "precision", "recall", "f1", "accuracy", "balanced_accuracy")},
            **{k_: int(sum(f[k_] for f in fold_m)) for k_ in ("tp", "fp", "fn", "tn")},
            **{f"ap_fold{k}": fold_m[k]["ap"] for k in C.FOLDS}}
    if probability:
        cal = calibrate(rs, folds); pc = np.concatenate(cal)
        base.update({"brier_raw": float(brier_score_loss(y, s)), "brier_calibrated": float(brier_score_loss(y, pc)), "ece_raw": ece(y, s), "ece_calibrated": ece(y, pc)})
    cl, stats, f1 = C.alert_stats(us)
    rows = []
    for b in BUDGETS:
        tot, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, b))
        d = C.describe(tot)
        leads = []
        for u, k in zip(us, folds):
            c = chosen[int(k)]
            if c is not None:
                leads += [x for x in alerts.evaluate_unit(u, c[1], c[2], c[3], c[0], want_leads=True)[1] if x is not None]
        rows.append({**base, "budget": b, "faults": int(d["events"]), "detected": int(d["detected"]), "detected_share": d["detected_share"], "early7": int(d["early"]),
                     "early7_share": d["early_share"], "mean_lead_days": float(np.mean(leads)) if leads else np.nan, "median_lead_days": float(np.median(leads)) if leads else np.nan,
                     "alert_precision": d["alert_precision"], "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"]})
    return rows


def compare(table, control, candidate):
    """The pre-set rule (plan.md rule 2), for one variant's rows at budget 0.5."""
    t = table[table.budget == .5].set_index(["variant", "name"])
    out = []
    for v in sorted(set(table.variant)):
        a, b = t.loc[(v, candidate)], t.loc[(v, control)]
        out.append({"variant": v, "ap_gain": a.ap - b.ap, "folds_up": int(sum(a[f"ap_fold{k}"] > b[f"ap_fold{k}"] for k in C.FOLDS)),
                    "early7_change": a.early7_share - b.early7_share, "detected_change": a.detected_share - b.detected_share})
    kept = all(o["ap_gain"] >= .01 and o["folds_up"] >= 3 for o in out) and not all(o["early7_change"] < -.03 for o in out)
    return out, kept
