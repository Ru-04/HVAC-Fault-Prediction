"""P01: recompute the reported Phase 2 / Phase 1 baseline numbers from the saved files and compare them with what the brief states.
   python phase3/src/p01_baseline.py  ->  phase3/outputs/p01/{recomputed,claims,original_vs_new}.csv"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score, precision_recall_curve
import p3common as C
from phase2 import alerts


def f1_threshold(y, s):
    pr, rc, th = precision_recall_curve(y, s)
    return float(th[int(np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-12))[:-1]))])


def main():
    out = C.out_dir("p01")
    recomputed = []
    for v in ("A", "B"):
        folds = np.array([m["fold"] for m in C.meta(v)])
        for name in ("rf", "xgb", "lr", "lstm", "calendar", "hybrid"):
            sc = C.scores(v, name)
            rs = C.rows(v, sc)
            y = np.concatenate([r[0] for r in rs]); s = np.concatenate([r[1] for r in rs])
            tp = fp = fn = 0
            per_fold = []
            for k in C.FOLDS:
                t = f1_threshold(np.concatenate([rs[i][0] for i in np.flatnonzero(folds != k)]), np.concatenate([rs[i][1] for i in np.flatnonzero(folds != k)]))
                yk = np.concatenate([rs[i][0] for i in np.flatnonzero(folds == k)]); p = np.concatenate([rs[i][1] for i in np.flatnonzero(folds == k)]) >= t
                sk = np.concatenate([rs[i][1] for i in np.flatnonzero(folds == k)])
                a, b, c = int((p & (yk == 1)).sum()), int((p & (yk == 0)).sum()), int((~p & (yk == 1)).sum())
                per_fold.append({"ap": AP(yk, sk), "roc_auc": roc_auc_score(yk, sk), "precision": a / (a + b), "recall": a / (a + c), "f1": 2 * a / (2 * a + b + c)})
                tp += int((p & (yk == 1)).sum()); fp += int((p & (yk == 0)).sum()); fn += int((~p & (yk == 1)).sum())
            pr, rc = tp / (tp + fp), tp / (tp + fn)
            us = C.units(v, sc)
            cl, stats, f1 = C.alert_stats(us)
            tot, _ = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, 0.5))
            d = C.describe(tot)
            recomputed.append({"variant": v, "model": name, "rows": len(y), "prevalence": y.mean(), "ap": AP(y, s), "roc_auc": roc_auc_score(y, s),
                               "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc), "events": d["events"], "detected_share": d["detected_share"],
                               "early7_share": d["early_share"], "fa_per_chiller_month": d["fa_per_chiller_month"], "alert_precision": d["alert_precision"],
                               "time_in_alert": d["share_time_in_alert"],
                               **{f"{k_}_foldmean": float(np.mean([f_[k_] for f_ in per_fold])) for k_ in per_fold[0]}})
            print(v, name, "done", flush=True)
    rec = pd.DataFrame(recomputed)
    rec.to_csv(out / "recomputed.csv", index=False)

    # claims of the brief (section 4, variant A, 14 days) against the recomputation, tolerance = rounding of the stated figure
    a = rec[rec.variant == "A"].set_index("model")
    claims = [("RF average precision", .667, a.ap_foldmean["rf"], .0006), ("RF ROC-AUC", .808, a.roc_auc_foldmean["rf"], .0006), ("RF precision", .574, a.precision_foldmean["rf"], .0006),
              ("RF recall", .685, a.recall_foldmean["rf"], .0006), ("RF F1", .624, a.f1_foldmean["rf"], .0006), ("RF events detected", .81, a.detected_share["rf"], .006),
              ("RF 7-day early", .42, a.early7_share["rf"], .006), ("RF false alerts / chiller-month", .47, a.fa_per_chiller_month["rf"], .006),
              ("XGB average precision (about)", .649, a.ap_foldmean["xgb"], .0006), ("LSTM average precision (about)", .587, a.ap_foldmean["lstm"], .0006)]
    perf = pd.concat([pd.read_csv(C.ROOT / f"outputs/exp/perf/rows_{v}.csv").assign(variant=v) for v in ("A", "B")])
    tr = perf[(perf.variant == "A") & (perf.model == "rf") & (perf.h == 14) & (perf.set == "development")].groupby("split").ap.mean()
    claims.append(("RF training minus validation AP (fold means)", .22, float(tr["training"] - tr["validation"]), .006))
    s100 = pd.read_csv(C.ROOT / "outputs/metrics/stress_results.csv")
    s100 = s100[s100.budget == 0.5].set_index("approach")
    for m, before, after in (("rf", .735, .834), ("xgb", .728, .816), ("lstm", .753, .862)):
        claims += [(f"seed-100 {m} AP, all features", before, s100.average_precision[f"{m}|all"], .0006),
                   (f"seed-100 {m} AP, without load-derived", after, s100.average_precision[f"{m}|no_load"], .0006)]
    l = s100.loc["lstm|no_load"]
    claims += [("seed-100 reduced LSTM faults warned 7 days early (of 3)", 3, l.early, 0), ("seed-100 reduced LSTM false alerts / month", .34, l.false_alerts_per_month, .006)]
    c = pd.DataFrame(claims, columns=["claim", "stated", "recomputed", "tolerance"])
    c["verified"] = (c.stated - c.recomputed).abs() <= c.tolerance
    c.to_csv(out / "claims.csv", index=False)

    fleets = perf[(perf.h == 14) & (perf.set != "development")]
    cmp_ = []
    for (v, st), g in fleets.groupby(["variant", "set"]):
        g = g.groupby("model").ap.mean()
        for m in ("rf", "xgb", "lstm"):
            if f"original_{m}" in g.index:
                cmp_.append({"variant": v, "set": st, "model": m, "ap_original": g[f"original_{m}"], "ap_new": g[m]})
    cmp_ = pd.DataFrame(cmp_); cmp_.to_csv(out / "original_vs_new.csv", index=False)

    pd.set_option("display.width", 200)
    print(rec.round(3).to_string(index=False))
    print(c.round(4).to_string(index=False))
    print("claims verified:", int(c.verified.sum()), "of", len(c))
    print("original vs new AP comparisons:", len(cmp_), "| new higher:", int((cmp_.ap_new > cmp_.ap_original).sum()), "| sets:", sorted(cmp_.set.unique()))
    print("seed-100 positive share (= no-skill AP):", round(float(s100.positive_share["rf|all"]), 3),
          "| reduced LSTM share of time in alert:", round(float(l.share_of_time_in_alert), 3))


if __name__ == "__main__":
    main()
