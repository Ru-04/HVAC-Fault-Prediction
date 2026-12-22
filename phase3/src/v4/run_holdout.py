"""v4 data, final evaluation split: fit the frozen Random Forest (control and final feature sets) on the 24 v4 development chillers, apply the alert rule chosen on the
development out-of-fold scores (at 0.5 false alerts per chiller-month) UNCHANGED to the 12 regular and 8 irregular v4 holdout chillers.
Nothing is tuned on the holdout chillers; they are scored once.   python phase3/src/v4/run_holdout.py A|B   ->  phase3/outputs_v4/holdout_{v}_{chillers,events}.csv"""
import sys
import env
from env import C, p3run, fleet
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
import p3features, p3long, final_rf, p16_alerts as P16, evalkit as K
from phase2 import alerts, models

SETS = ("holdout_regular", "holdout_irregular")
GROUP = {"holdout_regular": "regular schedule", "holdout_irregular": "irregular schedule"}
SYS = {"control (original RF)": ("control", ("base",)), "final (RF + degradation features)": ("degradation", ("base", "degradation"))}


def main(v):
    dev = C.fleet.load_set("development", v, "P0")
    test, where = {}, {}
    for st in SETS:
        for cid, ch in C.fleet.load_set(st, v, "P0").items():
            test[f"{st}:{cid}"] = ch; where[f"{st}:{cid}"] = st
    fold = C.fleet.build_final(dev, test)
    extra = dict(p3long.extras_all("development", v, dev))
    for st in SETS:
        for cid, X in p3long.extras_all(st, v, C.fleet.load_set(st, v, "P0")).items(): extra[f"{st}:{cid}"] = X
    fold = p3features.augment(fold, extra)
    g = p3run.feature_groups(fold)
    chill, evs = [], []
    for system, (key, groups) in SYS.items():
        cols = list(dict.fromkeys(c for n in groups for c in g[n]))
        model, _ = models.fit_model("rf", C.SELECTION[v]["best"]["rf"], fold, cols, h=14, seed=42, n_jobs=4)
        scores = model.predict_items(fold["val"])
        for exp in (14, 7):
            op = final_rf.operating_point(v, key, exp)
            opt = (op["smoothing"], op["threshold"], op["threshold"], op["consecutive_rows"], op["close_hours"])
            for it, s in zip(fold["val"], scores):
                off = it["offset"]; lab = np.nan_to_num(it["label"][14][off:]); sc = it["scored"][14][off:]
                u = alerts.make_unit(0, it["cid"], s, it["fault_seg"], it["onsets"][14], lab, sc, 14)
                stat = dict(zip(alerts.STAT, P16.stats_custom([u], [opt], K.above_fn, expire=exp * 96)[0, 0]))
                st = where[it["cid"]]; cid = it["cid"].split(":", 1)[1]
                ev_table = pd.read_csv(C.fleet.fio.FLEET / st / f"variant_{v}" / cid / "metadata" / "fault_events.csv", parse_dates=["onset"])
                evs += [{**r, "set": st, "group": GROUP[st], "system": system, "expiry_days": exp, "variant": v}
                        for r in K.unit_events(u, opt, K.event_types(ev_table, len(u["onsets"])), exp)]
                ok = sc & ~np.isnan(s)
                chill.append({"variant": v, "system": system, "expiry_days": exp, "set": st, "group": GROUP[st], "chiller": cid,
                              "ap": float(AP(lab[ok], s[ok])) if lab[ok].sum() and (lab[ok] == 0).sum() else np.nan, "prevalence": float(lab[ok].mean()), **stat,
                              "threshold": op["threshold"], "k": op["consecutive_rows"], "close_h": op["close_hours"]})
        print(v, system, "done", flush=True)
    pd.DataFrame(chill).to_csv(C.OUT / f"holdout_{v}_chillers.csv", index=False)
    pd.DataFrame(evs).to_csv(C.OUT / f"holdout_{v}_events.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
