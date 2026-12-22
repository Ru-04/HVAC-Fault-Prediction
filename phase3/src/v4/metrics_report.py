"""Full classification report from saved/recomputed scores and labels (nothing estimated). Window level, alert level, chiller-level bootstrap intervals.
   python phase3/src/v4/metrics_report.py dev original|v4 A|B       development out-of-fold scores, nested thresholds (chosen on the other 3 chiller groups)
   python phase3/src/v4/metrics_report.py holdout v4 A|B            refit on the 24 v4 development chillers, score the 20 untouched v4 holdout chillers (also saves predictions)
   python phase3/src/v4/metrics_report.py confirm original A|B      saved final-model predictions of the original confirmation fleets (control model predictions were not saved)
-> phase3/outputs_v4/metrics/{window,alert}_{split}_{data}_{v}.csv

Units. Window = one 15-minute row that is scored (fault-free, not a gap, after 30 d commissioning, label known); label = a fault onset follows within 14 days.
 Window metrics use a score threshold only (no alert logic).  Alert metrics use the whole alert mechanism: threshold, k consecutive rows, close time, 7-day expiry.
 Thresholds: ALERT = the deployed alert threshold (best early warning within 0.5 false alerts/chiller-month, chosen on development data only: nested on the other
 folds for out-of-fold results; on all development out-of-fold scores for the holdout/confirmation fleets). F1 = threshold maximising F1 on the same development data."""
import sys
mode, data, v = sys.argv[1], sys.argv[2], sys.argv[3]
if data == "v4":
    import env
else:
    import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import numpy as np, pandas as pd, joblib
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC, precision_recall_curve
import p3common as C, p3run, p16_alerts as P16, final_rf, evalkit as K
from phase2 import alerts

ROOT = C.ROOT
OUT = ROOT / "phase3" / "outputs_v4" / "metrics"; OUT.mkdir(parents=True, exist_ok=True)
B_COUNT, B_RANK, STRIDE = 1000, 150, 4
rng = np.random.default_rng(2026)
SYSTEMS = {"control": ("control (original RF)", "control__rf"), "final": ("final (RF + degradation features)", "plus_degradation__rf")}
SPLIT_NAME = {"dev": "development OOF", "holdout": "v4 holdout", "confirm": "original confirmation fleets"}


def cm(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(x, float) for x in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        pr, rc, sp = tp / (tp + fp), tp / (tp + fn), tn / (tn + fp)
        f = lambda b: (1 + b * b) * pr * rc / (b * b * pr + rc)
        return {"accuracy": (tp + tn) / (tp + fp + fn + tn), "precision": pr, "recall": rc, "specificity": sp, "fpr": fp / (fp + tn), "fnr": fn / (fn + tp), "f1": f(1), "f2": f(2)}


def ci(fn, n_units, B):
    pick = rng.integers(0, n_units, (B, n_units))
    return fn(pick)


def window_rows(label, cases, thr_kind):
    """cases: list of dict(chiller, group, y, s, s_alert, thr) per chiller. Returns one result row per group (and 'all')."""
    rows = []
    groups = ["all"] + sorted({c["group"] for c in cases})
    for g in groups:
        cs = [c for c in cases if g == "all" or c["group"] == g]
        cnt = np.array([[(c["pred"] & (c["y"] == 1)).sum(), (c["pred"] & (c["y"] == 0)).sum(), (~c["pred"] & (c["y"] == 1)).sum(), (~c["pred"] & (c["y"] == 0)).sum()] for c in cs])
        tot = cnt.sum(0); m = cm(*tot)
        y = np.concatenate([c["y"] for c in cs]); s = np.concatenate([c["s"] for c in cs])
        row = {**label, "threshold_kind": thr_kind, "group": g, "chillers": len(cs), "rows": int(len(y)), "positives": int(y.sum()), "negatives": int((y == 0).sum()),
               "prevalence": float(y.mean()), "TP": int(tot[0]), "FP": int(tot[1]), "FN": int(tot[2]), "TN": int(tot[3]), **{k: float(x) for k, x in m.items()},
               "average_precision_pooled": float(AP(y, s)), "roc_auc_pooled": float(AUC(y, s)),
               "threshold_min": float(min(c["thr"] for c in cs)), "threshold_max": float(max(c["thr"] for c in cs))}
        if cs and all("fold" in c for c in cs):
            row["average_precision_fold_mean"] = float(np.mean([AP(np.concatenate([c["y"] for c in cs if c["fold"] == k]), np.concatenate([c["s"] for c in cs if c["fold"] == k])) for k in sorted({c["fold"] for c in cs})]))
        # chiller-level bootstrap (resample whole chillers; rows of one chiller are never treated as independent)
        if len(cs) >= 5:
            def f(pick):
                t = cnt[pick].sum(1); return cm(t[..., 0], t[..., 1], t[..., 2], t[..., 3])
            bm = ci(f, len(cs), B_COUNT)
            for k in m: row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.nanpercentile(bm[k], [2.5, 97.5]))
            ys = [c["y"][::STRIDE] for c in cs]; ss = [c["s"][::STRIDE] for c in cs]
            aps, aucs = [], []
            for pick in rng.integers(0, len(cs), (B_RANK, len(cs))):
                yy = np.concatenate([ys[i] for i in pick]); sc_ = np.concatenate([ss[i] for i in pick])
                aps.append(AP(yy, sc_)); aucs.append(AUC(yy, sc_))
            row["average_precision_lo"], row["average_precision_hi"] = (float(x) for x in np.percentile(aps, [2.5, 97.5]))
            row["roc_auc_lo"], row["roc_auc_hi"] = (float(x) for x in np.percentile(aucs, [2.5, 97.5]))
        rows.append(row)
    return rows


def alert_rows(label, stat, groups):
    """stat: array [chiller, STAT]; groups: list of group names per chiller."""
    S = alerts.STAT; ix = {k: S.index(k) for k in S}
    out = []
    for g in ["all"] + sorted(set(groups)):
        sel = np.array([g == "all" or x == g for x in groups]); st = stat[sel]
        def f(a):
            t = a.sum(0) if a.ndim == 2 else a.sum(1)
            true = t[..., ix["detected"]] + t[..., ix["duplicate"]]
            return {"fault_detection": t[..., ix["detected"]] / t[..., ix["faults"]], "early_warning_ge7d": t[..., ix["early"]] / t[..., ix["faults"]],
                    "alert_precision": true / (true + t[..., ix["false"]]), "false_alerts_per_chiller_month": t[..., ix["false"]] / (t[..., ix["scored_rows"]] / 96 / alerts.DAYS_PER_MONTH),
                    "time_in_alert": t[..., ix["alert_rows"]] / t[..., ix["rows"]]}
        pt = f(st); row = {**label, "group": g, "chillers": int(sel.sum()), "fault_events": int(st[:, ix["faults"]].sum()), "events_detected": int(st[:, ix["detected"]].sum()),
                           "true_alerts": int((st[:, ix["detected"]] + st[:, ix["duplicate"]]).sum()), "false_alerts": int(st[:, ix["false"]].sum()), "alerts_total": int(st[:, ix["alerts"]].sum()),
                           **{k: float(x) for k, x in pt.items()}}
        if sel.sum() >= 5:
            pick = rng.integers(0, sel.sum(), (B_COUNT, sel.sum()))
            bm = f(st[pick])
            for k in pt: row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.nanpercentile(bm[k], [2.5, 97.5]))
        out.append(row)
    return out


def f1_threshold(y, s):
    pr, rc, th = precision_recall_curve(y, s); return float(th[int(np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-12))[:-1]))])


def dev(v):
    meta = C.meta(v); folds = np.array([m["fold"] for m in meta])
    win, alr = [], []
    for key, (system, name) in SYSTEMS.items():
        sc = C.scores(v, "rf") if key == "control" else p3run.load(v, name)
        us = C.units(v, sc)
        valid = [u["scored"] & ~np.isnan(u["score"]["none"]) for u in us]
        yv = [u["label"][m].astype(int) for u, m in zip(us, valid)]; sv = [u["score"]["none"][m] for u, m in zip(us, valid)]
        thr_f1 = {int(k): f1_threshold(np.concatenate([yv[i] for i in np.flatnonzero(folds != k)]), np.concatenate([sv[i] for i in np.flatnonzero(folds != k)])) for k in sorted(set(folds))}
        cl = P16.grid(us); keyc = [(c[0], c[1], c[3], c[4]) for c in cl]; f1t = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
        for exp in (7, 14):
            stats = P16.stats_custom(us, cl, K.above_fn, cooldown=0, expire=exp * 96)
            tot, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, keyc, f1t, m, .5))
            label = {"data": data, "variant": v, "system": system, "split": SPLIT_NAME["dev"], "alert_expiry_days": exp}
            ca, cf = [], []
            for i, (u, m) in enumerate(zip(us, valid)):
                k = int(folds[i]); c = chosen[k]; grp = "regular schedule"
                p_a = np.zeros(m.sum(), bool) if c is None else (np.nan_to_num(u["score"][c[0]], nan=-np.inf) >= c[1])[m]
                ca.append({"chiller": u["chiller"], "group": grp, "fold": k, "y": yv[i], "s": sv[i], "pred": p_a, "thr": float("nan") if c is None else float(c[1])})
                cf.append({"chiller": u["chiller"], "group": grp, "fold": k, "y": yv[i], "s": sv[i], "pred": sv[i] >= thr_f1[k], "thr": thr_f1[k]})
            win += window_rows(label, ca, "alert threshold (nested)") + (window_rows(label, cf, "F1-maximising threshold (nested)") if exp == 7 else [])
            alr += alert_rows(label, tot, [c["group"] for c in ca])
    return win, alr


def save(win, alr, tag):
    pd.DataFrame(win).to_csv(OUT / f"window_{tag}_{data}_{v}.csv", index=False); pd.DataFrame(alr).to_csv(OUT / f"alert_{tag}_{data}_{v}.csv", index=False)
    print(tag, data, v, "window rows", len(win), "alert rows", len(alr), flush=True)


def holdout(v):
    """Refit exactly as run_holdout.py (frozen forest, seed 42) and keep the scores; thresholds from the development out-of-fold scores only."""
    import p3features, p3long
    from phase2 import models
    dev_ = C.fleet.load_set("development", v, "P0"); test, where = {}, {}
    SETS = ("holdout_regular", "holdout_irregular"); GROUP = {"holdout_regular": "regular schedule", "holdout_irregular": "irregular schedule"}
    for st in SETS:
        for cid, ch in C.fleet.load_set(st, v, "P0").items(): test[f"{st}:{cid}"] = ch; where[f"{st}:{cid}"] = st
    fold = C.fleet.build_final(dev_, test)
    extra = dict(p3long.extras_all("development", v, dev_))
    for st in SETS:
        for cid, X in p3long.extras_all(st, v, C.fleet.load_set(st, v, "P0")).items(): extra[f"{st}:{cid}"] = X
    fold = p3features.augment(fold, extra); g = p3run.feature_groups(fold)
    win, alr, preds = [], [], []
    for key, (system, name) in SYSTEMS.items():
        groups = ("base",) if key == "control" else ("base", "degradation")
        cols = list(dict.fromkeys(c for n in groups for c in g[n]))
        model, _ = models.fit_model("rf", C.SELECTION[v]["best"]["rf"], fold, cols, h=14, seed=42, n_jobs=4)
        scores = model.predict_items(fold["val"])
        sc_dev = C.scores(v, "rf") if key == "control" else p3run.load(v, name)
        ud = C.units(v, sc_dev); vd = [u["scored"] & ~np.isnan(u["score"]["none"]) for u in ud]
        thr_f1 = f1_threshold(np.concatenate([u["label"][m].astype(int) for u, m in zip(ud, vd)]), np.concatenate([u["score"]["none"][m] for u, m in zip(ud, vd)]))
        for exp in (7, 14):
            op = final_rf.operating_point(v, "control" if key == "control" else "degradation", exp); opt = (op["smoothing"], op["threshold"], op["threshold"], op["consecutive_rows"], op["close_hours"])
            ca, cf, stat, grp = [], [], [], []
            for it, s in zip(fold["val"], scores):
                off = it["offset"]; lab = np.nan_to_num(it["label"][14][off:]); scd = it["scored"][14][off:]
                u = alerts.make_unit(0, it["cid"], s, it["fault_seg"], it["onsets"][14], lab, scd, 14)
                m = scd & ~np.isnan(s); st = where[it["cid"]]; cid = it["cid"].split(":", 1)[1]
                ca.append({"chiller": cid, "group": GROUP[st], "y": lab[m].astype(int), "s": s[m], "pred": (np.nan_to_num(u["score"][op["smoothing"]], nan=-np.inf) >= op["threshold"])[m], "thr": op["threshold"]})
                cf.append({"chiller": cid, "group": GROUP[st], "y": lab[m].astype(int), "s": s[m], "pred": s[m] >= thr_f1, "thr": thr_f1})
                stat.append(P16.stats_custom([u], [opt], K.above_fn, expire=exp * 96)[0, 0]); grp.append(GROUP[st])
                if exp == 7:
                    starts, state = P16.with_cooldown(K.above_fn(u, *opt[:3]), op["consecutive_rows"], int(op["close_hours"] * 4), 7 * 96, 0)
                    new = np.zeros(len(s), int); new[np.asarray(starts, int)] = 1
                    preds.append(pd.DataFrame({"system": system, "set": st, "chiller": cid, "row_in_segment": np.arange(len(s)), "label_14d": lab.astype(int), "scored": scd.astype(int), "fault": np.asarray(it["fault_seg"], int)[:len(s)],
                                                "score": s, "alert_open": np.asarray(state, int), "new_alert": new}))
            label = {"data": data, "variant": v, "system": system, "split": SPLIT_NAME["holdout"], "alert_expiry_days": exp}
            win += window_rows(label, ca, "alert threshold (from development OOF)") + (window_rows(label, cf, "F1-maximising threshold (from development OOF)") if exp == 7 else [])
            alr += alert_rows(label, np.array(stat), grp)
    pd.concat(preds).to_csv(ROOT / "phase3" / "outputs_v4" / f"predictions_holdout_{v}.csv.gz", index=False)
    return win, alr


def confirm(v):
    """Original data, final model only (the saved predictions); alert statistics from the saved robustness run with the same 7-day rule."""
    rule = __import__("json").loads((ROOT / "phase3/models" / f"final_alert_rule_{v}.json").read_text())
    sc = p3run.load(v, "plus_degradation__rf"); ud = C.units(v, sc); vd = [u["scored"] & ~np.isnan(u["score"]["none"]) for u in ud]
    thr_f1 = f1_threshold(np.concatenate([u["label"][m].astype(int) for u, m in zip(ud, vd)]), np.concatenate([u["score"]["none"][m] for u, m in zip(ud, vd)]))
    GROUP = {"pilot": "regular schedule", "rep1": "regular schedule", "rep2": "regular schedule", "rep3": "regular schedule", "stress": "stress", "memoryless": "memoryless schedule", "irregular_dev": "irregular schedule"}
    ca, cf = [], []
    for st in GROUP:
        d = pd.read_csv(ROOT / "phase3/outputs/predictions" / f"predictions_{v}_{st}.csv.gz")
        for cid, h in d.groupby("chiller"):
            m = (h.scored == 1) & h.score.notna(); y = h.label_14d[m].to_numpy(int); s = h.score[m].to_numpy()
            ca.append({"chiller": cid, "group": GROUP[st], "y": y, "s": s, "pred": s >= rule["threshold"], "thr": rule["threshold"]})
            cf.append({"chiller": cid, "group": GROUP[st], "y": y, "s": s, "pred": s >= thr_f1, "thr": thr_f1})
    label = {"data": data, "variant": v, "system": SYSTEMS["final"][0], "split": SPLIT_NAME["confirm"], "alert_expiry_days": 7}
    win = window_rows(label, ca, "alert threshold (from development OOF)") + window_rows(label, cf, "F1-maximising threshold (from development OOF)")
    r = pd.read_csv(ROOT / "phase3/outputs/robustness" / f"results_expiry7_{v}.csv"); r = r[r.system == "degradation_expiry7"].copy()
    r["group"] = r.group.astype(str); r["rows_"] = r["rows"]
    stat = r[["faults", "detected", "early", "false", "duplicate", "rows", "alert_rows", "alerts", "scored_rows"]].to_numpy(float)
    return win, alert_rows(label, stat, list(r.group))


if __name__ == "__main__":
    if mode == "dev": save(*dev(v), "dev")
    elif mode == "holdout": save(*holdout(v), "holdout")
    elif mode == "confirm": save(*confirm(v), "confirm")
