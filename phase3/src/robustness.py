"""Brief section 25: do fixed systems hold up on fleets not used to design them, including irregular fault schedules?
   python phase3/src/robustness.py A|B name=group,group [name=group,group ...]
   ->  phase3/outputs/robustness/results_{A,B}.csv
Each system is a random forest (the selected settings) on the named column groups, fitted on all 24 development chillers. Its
alert operating point is the one chosen on the development out-of-fold scores at .5 false alerts per chiller-month and is applied
unchanged. Nothing is selected on these fleets. They were looked at in Phase 2, so they are not untouched test data; the sealed
sets are not opened."""
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
import p3common as C
import p3run, p3features, p3long
from phase2 import alerts, models

TEST_SETS = ("pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev")
GROUP_OF = {"pilot": "regular schedule", "rep1": "regular schedule", "rep2": "regular schedule", "rep3": "regular schedule",
            "stress": "stress", "memoryless": "memoryless schedule", "irregular_dev": "irregular schedule"}


def columns(fold, groups):
    g = p3run.feature_groups(fold)
    extra = {"physics": "p_", "indicators": "i_"}
    cols = []
    for name in groups:
        cols += [c for c in fold["train"].columns if c.startswith(extra[name])] if name in extra else g[name]
    return list(dict.fromkeys(cols))


SAVED = {"control": "control__rf", "degradation": "plus_degradation__rf", "history_full": "plus_history__rf", "history_basic": "plus_history_basic__rf",
         "degradation_history_basic": "degradation_history_basic__rf",
         "long": "plus_long__rf", "degradation_long": "degradation_long__rf"}


def operating_point(variant, name, groups):
    """(smoothing, threshold, k, close hours) from the development out-of-fold scores of the same system."""
    saved = SAVED[name]
    sc = C.scores(variant, "rf") if saved == "control__rf" else p3run.load(variant, saved)
    cl, stats, f1 = C.alert_stats(C.units(variant, sc))
    j = alerts.select(stats, cl, f1, np.ones(24, bool), .5)
    return cl[j]


EXPIRY = int(os.environ.get("ROB_EXPIRY", "0"))      # 0: the project rule (alerts expire after 14 days); 7: 7-day expiry


def main(variant, systems):
    out = C.out_dir("robustness") / (f"results_expiry{EXPIRY}_{variant}.csv" if EXPIRY else f"results_{variant}.csv")
    tag = f"_expiry{EXPIRY}" if EXPIRY else ""
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["system", "set", "chiller"])
    rows = done.to_dict("records")
    todo = {n: g for n, g in systems.items() if n + tag not in set(done.system)}
    if not todo:
        return
    dev = C.fleet.load_set("development", variant, "P0")
    test, where = {}, {}
    for st in TEST_SETS:
        for cid, ch in C.fleet.load_set(st, variant, "P0").items():
            test[f"{st}:{cid}"] = ch; where[f"{st}:{cid}"] = st
    fold = C.fleet.build_final(dev, test)
    extra = dict(p3long.extras_all("development", variant, dev))
    for st in TEST_SETS:
        for cid, X in p3long.extras_all(st, variant, C.fleet.load_set(st, variant, "P0")).items():
            extra[f"{st}:{cid}"] = X
    fold = p3features.augment(fold, extra)
    if any(g in ("physics", "indicators") for gs in todo.values() for g in gs):
        import p07b_physics
        more = dict(p07b_physics.extras(variant))
        fold = p3features.augment(fold, more)
    for name, groups in todo.items():
        cfg = C.SELECTION[variant]["best"]["rf"]
        model, _ = models.fit_model("rf", cfg, fold, columns(fold, groups), h=14, seed=42, n_jobs=2)
        if EXPIRY:
            import final_rf, p16_alerts as P16
            op = final_rf.operating_point(variant, name, EXPIRY); sm, thr, k, close = op["smoothing"], op["threshold"], op["consecutive_rows"], op["close_hours"]
        else:
            sm, thr, k, close = operating_point(variant, name, groups)
        for it, s in zip(fold["val"], model.predict_items(fold["val"])):
            off = it["offset"]; lab = np.nan_to_num(it["label"][14][off:]); sc = it["scored"][14][off:]
            u = alerts.make_unit(0, it["cid"], s, it["fault_seg"], it["onsets"][14], lab, sc, 14)
            if EXPIRY:
                stat = dict(zip(alerts.STAT, P16.stats_custom([u], [(sm, thr, thr, k, close)], lambda uu, m_, hi, lo: np.nan_to_num(uu["score"][m_], nan=-np.inf) >= hi, expire=EXPIRY * 96)[0, 0]))
            else:
                stat = dict(zip(alerts.STAT, alerts.evaluate_unit(u, thr, k, close, sm)))
            ok = sc & ~np.isnan(s)
            rows.append({"variant": variant, "system": name + tag, "set": where[it["cid"]], "group": GROUP_OF[where[it["cid"]]], "chiller": it["cid"],
                         "ap": float(AP(lab[ok], s[ok])) if lab[ok].sum() and (lab[ok] == 0).sum() else np.nan, "prevalence": float(lab[ok].mean()), **stat})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(variant, name, "done", flush=True)


def summary():
    t = pd.concat([pd.read_csv(p) for p in sorted(C.out_dir("robustness").glob("results_*.csv"))])
    g = t.groupby(["variant", "system", "group"])
    s = g[["faults", "detected", "early", "false", "duplicate", "rows", "alert_rows", "scored_rows"]].sum()
    true = s.detected + s.duplicate
    out = pd.DataFrame({"chillers": g.size(), "faults": s.faults, "ap_mean": g.ap.mean(), "prevalence": g.prevalence.mean(), "detected_share": s.detected / s.faults,
                        "early_share": s.early / s.faults, "alert_precision": true / (true + s["false"]),
                        "fa_per_chiller_month": s["false"] / (s.scored_rows / 96 / alerts.DAYS_PER_MONTH), "time_in_alert": s.alert_rows / s.rows}).reset_index()
    out.to_csv(C.out_dir("robustness") / "summary.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        main(sys.argv[1], {a.split("=")[0]: a.split("=")[1].split(",") for a in sys.argv[2:]})
