"""Final Random Forest: fit on all 24 development chillers, score fleets, apply the frozen alert rule, write prediction files.

   python phase3/src/final_rf.py fit-predict A|B [set ...]    default sets: the non-sealed confirmation fleets
   python phase3/src/final_rf.py summary

SYSTEM (feature groups) is chosen by experiment P20 and written to phase3/models/final_config.json; nothing here tunes anything.
Hyperparameters are the frozen Phase 2 values (depth 10, min leaf 200, 200 trees, no class weights, sqrt features, seed 42).
The alert rule (smoothing, threshold, consecutive rows, close time, 7-day expiry) is the nested-free choice on the development out-of-fold scores of the SAME system
at 0.5 false alerts per chiller-month; it is applied to every other fleet without change.

Sealed final-test fleets are NOT in the default list. The loaders refuse them unless the project's own authorisation step has been run
(see src/phase2/sealed.py), which needs the user's written approval; this file never calls that step."""
import json, sys
import numpy as np, pandas as pd
import joblib
import p3common as C
import p3run, p3long
import p16_alerts as P16
from phase2 import alerts, models

CONFIRMATION_SETS = ("pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev")
MODELS = C.ROOT / "phase3" / "models"
OUT = C.ROOT / "phase3" / "outputs" / "predictions"
SYSTEMS = {"control": ("base",), "degradation": ("base", "degradation"), "long": ("base", "long"), "degradation_long": ("base", "degradation", "long")}
SAVED = {"control": "control__rf", "degradation": "plus_degradation__rf", "long": "plus_long__rf", "degradation_long": "degradation_long__rf"}


def system_name():
    return json.loads((MODELS / "final_config.json").read_text())["system"]


EXPIRY_DAYS = 7          # an alert that is still open after 7 days notifies again (the project rule used 14); see phase3/outputs/p16/seeds_{A,B}.csv


def operating_point(variant, system, expiry_days=EXPIRY_DAYS):
    """Alert setting from the development out-of-fold scores of the same system: most faults warned 7+ days early within 0.5 false alerts per chiller-month."""
    saved = SAVED[system]
    sc = C.scores(variant, "rf") if saved == "control__rf" else p3run.load(variant, saved)
    us = C.units(variant, sc)
    cl = P16.grid(us); key = [(c[0], c[1], c[3], c[4]) for c in cl]
    f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
    above = lambda u, sm, hi, lo: np.nan_to_num(u["score"][sm], nan=-np.inf) >= hi
    stats = P16.stats_custom(us, cl, above, cooldown=0, expire=expiry_days * 96)
    j = alerts.select(stats, key, f1, np.ones(24, bool), .5)
    sm, thr, k, close = key[j]
    return {"smoothing": sm, "threshold": float(thr), "consecutive_rows": int(k), "close_hours": float(close), "expiry_days": expiry_days}


def fit_predict(variant, sets=CONFIRMATION_SETS, system=None):
    system = system or system_name()
    dev = C.fleet.load_set("development", variant, "P0")
    test, where = {}, {}
    for st in sets:
        for cid, ch in C.fleet.load_set(st, variant, "P0").items():
            test[f"{st}:{cid}"] = ch; where[f"{st}:{cid}"] = st
    fold = C.fleet.build_final(dev, test)
    extra = dict(p3long.extras_all("development", variant, dev))
    for st in sets:
        for cid, X in p3long.extras_all(st, variant, C.fleet.load_set(st, variant, "P0")).items():
            extra[f"{st}:{cid}"] = X
    fold = p3run.p3features.augment(fold, extra)
    g = p3run.feature_groups(fold)
    cols = list(dict.fromkeys(c for name in SYSTEMS[system] for c in g[name]))
    cfg = C.SELECTION[variant]["best"]["rf"]
    model, _ = models.fit_model("rf", cfg, fold, cols, h=14, seed=42, n_jobs=2)
    op = operating_point(variant, system)
    MODELS.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": cols, "hyperparameters": cfg, "system": system, "operating_point": op, "variant": variant}, MODELS / f"final_rf_{variant}.joblib", compress=3)
    frames = []
    for it, s in zip(fold["val"], model.predict_items(fold["val"])):
        off = it["offset"]; idx = it["X"].index[off:]
        lab = np.nan_to_num(it["label"][14][off:]); sc = it["scored"][14][off:]
        u = alerts.make_unit(0, it["cid"], s, it["fault_seg"], it["onsets"][14], lab, sc, 14)
        above = np.nan_to_num(u["score"][op["smoothing"]], nan=-np.inf) >= op["threshold"]
        starts, state = P16.with_cooldown(above, op["consecutive_rows"], int(op["close_hours"] * 4), int(op["expiry_days"] * 96), 0)
        new = np.zeros(len(idx), int); new[np.asarray(starts, int)] = 1
        frames.append(pd.DataFrame({"timestamp": idx, "set": where[it["cid"]], "chiller": it["cid"].split(":", 1)[1], "model": f"Random Forest ({system})",
                                    "label_14d": lab.astype(int), "fault": np.asarray(it["fault_seg"], int)[:len(idx)] if len(it["fault_seg"]) >= len(idx) else 0,
                                    "scored": sc.astype(int), "score": s, "alert_open": np.asarray(state, int), "new_alert": new}))
    pred = pd.concat(frames, ignore_index=True)
    for st, g_ in pred.groupby("set"):
        g_.to_csv(OUT / f"predictions_{variant}_{st}.csv.gz", index=False)
    (MODELS / f"final_alert_rule_{variant}.json").write_text(json.dumps({"system": system, **op, "false_alert_budget_per_chiller_month": .5}, indent=2))
    print(variant, system, "fitted on", len(dev), "development chillers;", len(pred), "rows written for", sorted(set(where.values())), flush=True)
    return pred


if __name__ == "__main__":
    if sys.argv[1] == "fit-predict":
        fit_predict(sys.argv[2], tuple(sys.argv[3:]) or CONFIRMATION_SETS)
