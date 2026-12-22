"""P04: original (Phase 1) against improved (Phase 2) models at the SAME false-alert budgets, on the SAME rows.
   python phase3/src/p04_matched.py A   ->  phase3/outputs/p04/{matched,chance,paired,events}_A.csv

Original models: the frozen Phase 1 files, trained on one other chiller, scored here on the 24 development chillers' validation
segments. Improved models: saved out-of-fold scores of the same segments. For every system alike, the alert setting is chosen
on three folds (most 7-day-early warnings within the budget) and applied to the fourth, so no setting sees its own evaluation.
  nested           that procedure (the comparison to quote)
  envelope         setting chosen WITH the evaluation answers (optimistic; same realised budget for all)
  frozen_original  the thresholds Phase 1 actually shipped, unchanged
Chance reference: the same scores shifted in time by a random offset, evaluated with the same settings."""
import sys
if __name__ == "__main__":
    import tensorflow, keras  # noqa: F401,E401  first: stop early if the operating system refuses a library
import joblib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score
import p3common as C
from phase2 import alerts

BUDGETS = (.25, .5, 1.0)
NEW = ("rf", "xgb", "lr", "lstm", "calendar", "hybrid")
ORIG = ("original_rf", "original_xgb", "original_lstm")
SHIFTS = 200
BOOT = 2000


def original_scores(variant):
    cache = C.out_dir("cache") / f"original_{variant}.joblib"
    if cache.exists():
        return joblib.load(cache)
    from phase2 import original_eval
    chillers = C.fleet.load_set("development", variant, "P0")
    items = [it for k in C.FOLDS for it in C.fleet.get_fold("development", variant, "P0", k)["val"]]
    cands = original_eval.original_candidates("development", variant, chillers, items)
    meta = C.meta(variant)
    assert [it["cid"] for it in items] == [m["cid"] for m in meta]
    out = {}
    for c in cands:
        name = c["name"].replace("_h14", "")
        assert all(len(s) == m["n"] for s, m in zip(c["_scores"], meta)), "original scores are not on the same rows"
        out[name] = {"scores": c["_scores"], "alert": c["alert"]}
    joblib.dump(out, cache, compress=3)
    return out


def leads_of(us, chosen, folds):
    out = []
    for u, k in zip(us, folds):
        c = chosen[int(k)]
        if c is None:
            out.append([None] * len(u["onsets"]))
            continue
        sm, t, kk, close = c
        out.append(alerts.evaluate_unit(u, t, kk, close, sm, want_leads=True)[1])
    return out


def row_at(us, chosen, folds):
    """Timestamp precision / recall of the thresholded (smoothed) score used by each fold's alert setting."""
    tp = fp = fn = 0
    for u, k in zip(us, folds):
        c = chosen[int(k)]
        m = u["scored"] & ~np.isnan(u["score"]["none"])
        y = u["label"][m] == 1
        p = u["score"][c[0]][m] >= c[1] if c else np.zeros(len(y), bool)
        tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
    pr = tp / (tp + fp) if tp + fp else np.nan
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)


def chance(us, chosen, folds, rng):
    """Early / detected share when the score series of every chiller is rotated by a random offset of at least 30 days."""
    early, det, fa = [], [], []
    for _ in range(SHIFTS):
        tot = np.zeros((len(us), len(alerts.STAT)))
        for i, (u, k) in enumerate(zip(us, folds)):
            c = chosen[int(k)]
            if c is None:
                for name, val in (("faults", len(u["onsets"])), ("rows", u["n"]), ("scored_rows", u["n_scored"])):
                    tot[i, C.col(name)] = val
                continue
            sm, t, kk, close = c
            shift = int(rng.integers(30 * 96, u["n"] - 30 * 96))
            v = {**u, "score": {sm: np.roll(u["score"][sm], shift)}}
            tot[i] = alerts.evaluate_unit(v, t, kk, close, sm)
        d = C.describe(tot)
        early.append(d["early_share"]); det.append(d["detected_share"]); fa.append(d["fa_per_chiller_month"])
    return {"chance_early7_share": float(np.mean(early)), "chance_early7_hi95": float(np.quantile(early, .95)),
            "chance_detected_share": float(np.mean(det)), "chance_fa_per_chiller_month": float(np.mean(fa))}


def main(variant):
    rng = np.random.default_rng(0)
    out = C.out_dir("p04"); cache = C.out_dir("cache")
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    orig = original_scores(variant)
    matched, chance_rows, events, per_unit = [], [], [], {}
    for name in ORIG + NEW:
        sc = orig[name]["scores"] if name in ORIG else C.scores(variant, name)
        us = C.units(variant, sc)
        rs = C.rows(variant, sc)
        y = np.concatenate([r[0] for r in rs]); s = np.concatenate([r[1] for r in rs])
        base = {"variant": variant, "system": name, "phase": "1 (original)" if name in ORIG else "2", "rows": len(y), "ap": AP(y, s), "roc_auc": roc_auc_score(y, s),
                "ap_foldmean": float(np.mean([AP(np.concatenate([rs[i][0] for i in np.flatnonzero(folds == k)]), np.concatenate([rs[i][1] for i in np.flatnonzero(folds == k)])) for k in C.FOLDS]))}
        stats_file = cache / f"stats_{variant}_{name}.joblib"
        if stats_file.exists():
            cl, stats, f1 = joblib.load(stats_file)
        else:
            cl, stats, f1 = C.alert_stats(us)
            joblib.dump((cl, stats, f1), stats_file, compress=3)

        def record(mode, budget, tot, chosen):
            d = C.describe(tot)
            leads = [x for u in leads_of(us, chosen, folds) for x in u if x is not None]
            pr, rc, f = row_at(us, chosen, folds)
            matched.append({**base, "mode": mode, "budget": budget, "precision": pr, "recall": rc, "f1": f, "faults": int(d["events"]), "detected": int(d["detected"]),
                            "detected_share": d["detected_share"], "early7": int(d["early"]), "early7_share": d["early_share"],
                            "mean_lead_days": float(np.mean(leads)) if leads else np.nan, "median_lead_days": float(np.median(leads)) if leads else np.nan,
                            "alerts": int(d["alerts"]), "false_alerts": int(d["false_alerts"]), "alert_precision": d["alert_precision"],
                            "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"],
                            "folds_with_no_setting": sum(v is None for v in chosen.values())})
            return d

        for b in BUDGETS:
            tot, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, b))
            record("nested", b, tot, chosen)
            per_unit[(name, b)] = tot
            chance_rows.append({"variant": variant, "system": name, "budget": b, "early7_share": C.describe(tot)["early_share"],
                                "detected_share": C.describe(tot)["detected_share"], **chance(us, chosen, folds, rng)})
            for u, ld in zip(us, leads_of(us, chosen, folds)):
                for i, x in enumerate(ld):
                    events.append({"variant": variant, "system": name, "budget": b, "chiller": u["chiller"], "onset_row": int(u["onsets"][i]), "lead_days": x})
            j = alerts.select(stats, cl, f1, np.ones(len(us), bool), b)
            if j is not None:
                record("envelope", b, stats[j], {int(k): cl[j] for k in C.FOLDS})
            if name in ORIG:
                a = orig[name]["alert"].get(str(b), orig[name]["alert"].get(b))
                if a:
                    c = (a["smoothing"], a["threshold"], a["k"], a["close_h"])
                    tot = np.array([alerts.evaluate_unit(u, c[1], c[2], c[3], c[0]) for u in us], dtype=float)
                    record("frozen_original", b, tot, {int(k): c for k in C.FOLDS})
        pd.DataFrame(matched).to_csv(out / f"matched_{variant}.csv", index=False)
        pd.DataFrame(chance_rows).to_csv(out / f"chance_{variant}.csv", index=False)
        pd.DataFrame(events).to_csv(out / f"events_{variant}.csv", index=False)
        print(name, "done", flush=True)

    # paired differences improved - original, resampling chillers
    paired = []
    n = len(meta)
    for m in ("rf", "xgb", "lstm"):
        for b in BUDGETS:
            a, o = per_unit[(m, b)], per_unit[(f"original_{m}", b)]
            draws = rng.integers(0, n, (BOOT, n))
            for metric, num in (("early7_share", "early"), ("detected_share", "detected")):
                diff = np.array([(a[d, C.col(num)].sum() - o[d, C.col(num)].sum()) / a[d, C.col("faults")].sum() for d in draws])
                paired.append({"variant": variant, "model": m, "budget": b, "metric": metric,
                               "difference": float((a[:, C.col(num)].sum() - o[:, C.col(num)].sum()) / a[:, C.col("faults")].sum()),
                               "lo95": float(np.quantile(diff, .025)), "hi95": float(np.quantile(diff, .975))})
            f = lambda t, d: t[d, C.col("false")].sum() / (t[d, C.col("scored_rows")].sum() / 96 / alerts.DAYS_PER_MONTH)
            diff = np.array([f(a, d) - f(o, d) for d in draws])
            paired.append({"variant": variant, "model": m, "budget": b, "metric": "false_alerts_per_chiller_month",
                           "difference": float(f(a, np.arange(n)) - f(o, np.arange(n))), "lo95": float(np.quantile(diff, .025)), "hi95": float(np.quantile(diff, .975))})
    pd.DataFrame(paired).to_csv(out / f"paired_{variant}.csv", index=False)
    print("paired done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
