"""P02: precision-recall capability from the SAVED out-of-fold scores (development chillers, 14-day horizon).
   python phase3/src/p02_pr.py A   ->  phase3/outputs/p02/{curves,envelope,targets,alert_targets,fp_composition}_A.csv

Three different precisions are kept apart:
  timestamp precision  share of positive 15-min rows that are within 14 d before an onset
  alert precision      share of raised alerts that are followed by an onset within 14 d
  event detection      share of faults that received at least one alert (and at least 7 d ahead)
Calibration / evaluation partitions: every threshold or alert setting is chosen on three folds and applied to the fourth.
"envelope" rows are chosen WITH the evaluation answers and are optimistic upper bounds, never performance claims."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, precision_recall_curve
import p3common as C
from phase2 import alerts

MODELS = ("rf", "xgb", "lr", "lstm", "calendar", "hybrid")
P_TARGETS = (.70, .75, .80, .85, .90)
R_TARGETS = (.50, .60, .70, .80)
ALERT_P = (.50, .60, .70, .75, .80, .85, .90)
FIXED = {"k": 4, "close_h": 24, "sm": "none"}     # one plain alert rule for judging row thresholds at event level
BOOT = 2000


def counts(rs, t, idx):
    """Per unit (tp, fp, fn) at threshold t."""
    out = np.zeros((len(rs), 3))
    for i in idx:
        y, s = rs[i]; p = s >= t
        out[i] = ((p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum())
    return out


def pr_from(c):
    tp, fp, fn = c.sum(axis=0)
    pr = tp / (tp + fp) if tp + fp else np.nan
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0), tp + fp


def boot_ci(per_unit, fn, rng):
    n = len(per_unit)
    v = [fn(per_unit[rng.integers(0, n, n)]) for _ in range(BOOT)]
    v = np.array([x for x in v if np.isfinite(x)])
    return (float(np.quantile(v, .025)), float(np.quantile(v, .975))) if len(v) > BOOT * .5 else (np.nan, np.nan)


def pick(y, s, kind, target):
    """Threshold from the calibration rows; None if the target is not reachable there."""
    pr, rc, th = precision_recall_curve(y, s)
    pr, rc = pr[:-1], rc[:-1]
    if kind == "f1":
        return float(th[np.argmax(2 * pr * rc / np.maximum(pr + rc, 1e-12))])
    if kind == "recall":
        ok = np.flatnonzero(rc >= target)
        return float(th[ok[-1]]) if len(ok) else None
    n_pos_pred = np.array([(s >= t).sum() for t in th[:: max(len(th) // 4000, 1)]])      # thinned for speed
    idx = np.arange(0, len(th), max(len(th) // 4000, 1))
    ok = idx[(pr[idx] >= target) & (n_pos_pred >= .01 * len(y))]                          # a precision reached on <1 % of rows is noise
    return float(th[ok[0]]) if len(ok) else None


def context(variant):
    """Diagnostic only: per unit, rows inside an early degradation (> 14 d before onset) and rows during a harmless disturbance."""
    chillers = C.fleet.load_set("development", variant, "P0")
    out = []
    for m in C.meta(variant):
        t = m["times"]; early = np.zeros(m["n"], bool); dist = np.zeros(m["n"], bool)
        for e in chillers[m["cid"]]["events"].itertuples():
            early |= np.asarray((t >= e.degradation_start) & (t < e.onset - pd.Timedelta(days=14)))
        d = pd.read_csv(C.ROOT / f"data/fleet_v3/development/variant_{variant}/{m['cid']}/metadata/disturbances.csv", parse_dates=["start", "end"])
        for x in d.itertuples():
            dist |= np.asarray((t >= x.start) & (t <= x.end))
        ok = m["scored"][14]
        out.append((early[ok], dist[ok]))
    return out


def main(variant):
    rng = np.random.default_rng(0)
    out = C.out_dir("p02"); cache = C.out_dir("cache")
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    ctx = context(variant)
    curves, envelope, targets, alert_targets, comp = [], [], [], [], []
    for name in MODELS:
        sc = C.scores(variant, name)
        full = C.rows(variant, sc)
        # keep the context rows aligned: rows() drops rows without a score
        keep = [~np.isnan(s[m["scored"][14]]) for m, s in zip(meta, sc)]
        early = [c[0][k] for c, k in zip(ctx, keep)]; dist = [c[1][k] for c, k in zip(ctx, keep)]
        y = np.concatenate([r[0] for r in full]); s = np.concatenate([r[1] for r in full])
        pr, rc, th = precision_recall_curve(y, s)
        for i in np.unique(np.linspace(0, len(th) - 1, 600).astype(int)):
            curves.append({"variant": variant, "model": name, "threshold": th[i], "precision": pr[i], "recall": rc[i], "f1": 2 * pr[i] * rc[i] / max(pr[i] + rc[i], 1e-12),
                           "positives_predicted": int((s >= th[i]).sum())})
        # ---- optimistic envelope
        e = {"variant": variant, "model": name, "ap": AP(y, s), "prevalence": y.mean()}
        p_, r_ = pr[:-1], rc[:-1]
        for r_min in (.01, .05, .10, .25, .50):
            e[f"max_precision_at_recall_{int(r_min * 100)}"] = float(p_[r_ >= r_min].max())
        for pt in P_TARGETS:
            ok = (p_ >= pt)
            e[f"max_recall_at_precision_{int(pt * 100)}"] = float(r_[ok].max()) if ok.any() else 0.0
        for rt in R_TARGETS:
            e[f"max_precision_at_recall_ge_{int(rt * 100)}"] = float(p_[r_ >= rt].max())
        keep_neg = [~(ea & (r[0] == 0)) for ea, r in zip(early, full)]
        e["ap_without_early_degradation_negatives_DIAGNOSTIC"] = AP(np.concatenate([r[0][k] for r, k in zip(full, keep_neg)]), np.concatenate([r[1][k] for r, k in zip(full, keep_neg)]))
        envelope.append(e)

        # ---- row thresholds chosen on calibration folds
        us = C.units(variant, sc)
        wanted = [("f1", None)] + [("precision", p) for p in P_TARGETS] + [("recall", r) for r in R_TARGETS]
        for kind, target in wanted:
            tot = np.zeros((len(full), 3)); ev = np.zeros((len(us), len(alerts.STAT))); feasible = 0
            n_fp = n_early = n_dist = 0
            for k in C.FOLDS:
                tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
                t = pick(np.concatenate([full[i][0] for i in tr]), np.concatenate([full[i][1] for i in tr]), kind, target)
                if t is None:
                    for i in te:
                        tot[i] = (0, 0, full[i][0].sum())
                        for c, val in (("faults", len(us[i]["onsets"])), ("rows", us[i]["n"]), ("scored_rows", us[i]["n_scored"])):
                            ev[i, C.col(c)] = val
                    continue
                feasible += 1
                tot[te] = counts(full, t, te)[te]
                for i in te:
                    ev[i] = alerts.evaluate_unit(us[i], t, FIXED["k"], FIXED["close_h"], FIXED["sm"])
                    fp = (full[i][1] >= t) & (full[i][0] == 0)
                    n_fp += int(fp.sum()); n_early += int((fp & early[i]).sum()); n_dist += int((fp & dist[i] & ~early[i]).sum())
            p, r, f1, npos = pr_from(tot)
            lo_p, hi_p = boot_ci(tot, lambda c: pr_from(c)[0], rng)
            lo_r, hi_r = boot_ci(tot, lambda c: pr_from(c)[1], rng)
            d = C.describe(ev)
            targets.append({"variant": variant, "model": name, "target_kind": kind, "target": target, "folds_reachable": feasible,
                            "precision": p, "precision_lo": lo_p, "precision_hi": hi_p, "recall": r, "recall_lo": lo_r, "recall_hi": hi_r, "f1": f1, "positive_rows": int(npos),
                            "faults": int(d["events"]), "detected": int(d["detected"]), "missed": int(d["missed"]), "early7": int(d["early"]), "early7_share": d["early_share"],
                            "fa_per_chiller_month": d["fa_per_chiller_month"], "alert_precision": d["alert_precision"], "time_in_alert": d["share_time_in_alert"]})
            if n_fp:
                comp.append({"variant": variant, "model": name, "target_kind": kind, "target": target, "false_positive_rows": n_fp,
                             "share_in_early_degradation": n_early / n_fp, "share_in_harmless_disturbance": n_dist / n_fp,
                             "share_other": 1 - (n_early + n_dist) / n_fp})

        # ---- alert-precision targets chosen on calibration folds (full alert configuration grid)
        cl, stats, f1tab = C.alert_stats(us)
        import joblib
        joblib.dump((cl, stats, f1tab), cache / f"stats_{variant}_{name}.joblib", compress=3)
        a = stats[:, :, C.col("detected")] + stats[:, :, C.col("duplicate")]; false = stats[:, :, C.col("false")]
        for target in ALERT_P:
            def choose(st, mask, target=target):
                ta, fa = a[:, mask].sum(axis=1), false[:, mask].sum(axis=1)
                prec = ta / np.maximum(ta + fa, 1)
                ok = np.flatnonzero((prec >= target) & (ta + fa >= 10))
                if not len(ok):
                    return None
                early = st[ok][:, mask, C.col("early")].sum(axis=1); det = st[ok][:, mask, C.col("detected")].sum(axis=1)
                return int(ok[np.lexsort((-fa[ok], det, early))[-1]])
            tot, chosen = C.nested(cl, stats, folds, choose)
            d = C.describe(tot)
            def ap_of(t):
                ta = t[:, C.col("detected")].sum() + t[:, C.col("duplicate")].sum(); f = t[:, C.col("false")].sum()
                return ta / (ta + f) if ta + f else np.nan
            share = lambda name_: (lambda t: t[:, C.col(name_)].sum() / t[:, C.col("faults")].sum())
            lo, hi = boot_ci(tot, ap_of, rng); elo, ehi = boot_ci(tot, share("early"), rng)
            j = choose(stats, np.ones(len(us), bool))
            env = C.describe(stats[j]) if j is not None else None
            alert_targets.append({"variant": variant, "model": name, "alert_precision_target": target, "folds_reachable": sum(x is not None for x in chosen.values()),
                                  "alert_precision": d["alert_precision"], "alert_precision_lo": lo, "alert_precision_hi": hi, "alerts": int(d["alerts"]), "faults": int(d["events"]),
                                  "detected": int(d["detected"]), "detected_share": d["detected_share"], "early7": int(d["early"]), "early7_share": d["early_share"],
                                  "early7_lo": elo, "early7_hi": ehi, "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"],
                                  "ENVELOPE_detected_share": env["detected_share"] if env else 0.0, "ENVELOPE_early7_share": env["early_share"] if env else 0.0})
        for nm, data in (("curves", curves), ("envelope", envelope), ("targets", targets), ("alert_targets", alert_targets), ("fp_composition", comp)):
            pd.DataFrame(data).to_csv(out / f"{nm}_{variant}.csv", index=False)      # written after every model
        print(name, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
