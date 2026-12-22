"""Alert-expiry rule (P16: an alert expires 7 days after it opens, instead of after the 14-day horizon) checked over 5 seeds, original and final Random Forest.
   python phase3/src/p16_seeds.py A|B  ->  phase3/outputs/p16/seeds_{A,B}.csv     Same nested protocol, budget 0.5 false alerts per chiller-month."""
import sys
import joblib, numpy as np, pandas as pd
import p3common as C, p3run
import p16_alerts as P
from phase2 import alerts

DAY = 96


def final_scores(v, seed):
    if seed == 42:
        return p3run.load(v, "plus_degradation__rf")
    d = C.OUT / "seeds" / "oof" / f"seed{seed}" / v / "plus_degradation__rf"
    return [s for k in C.FOLDS for s in joblib.load(d / f"fold{k}.joblib")]


def main(v):
    out = C.out_dir("p16") / f"seeds_{v}.csv"
    folds = np.array([m["fold"] for m in C.meta(v)])
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["system"], r["seed"], r["rule"]) for r in rows}
    for seed in (42, 43, 44, 45, 46):
        for system, sc in (("original", p3run.load(v, f"seed{seed}__rf")), ("final", final_scores(v, seed))):
            us = C.units(v, sc); cl = P.grid(us); key = [(c[0], c[1], c[3], c[4]) for c in cl]
            f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
            for rule in ("absolute", "expiry7"):
                if (system, seed, rule) in done:
                    continue
                above = lambda u, sm, hi, lo: np.nan_to_num(u["score"][sm], nan=-np.inf) >= hi
                stats = P.stats_custom(us, cl, above, cooldown=0, expire=7 * DAY if rule == "expiry7" else None)
                tot, _ = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, key, f1, m, .5))
                d = C.describe(tot)
                rows.append({"variant": v, "system": system, "seed": seed, "rule": rule, "early7_share": d["early_share"], "detected_share": d["detected_share"], "alert_precision": d["alert_precision"],
                             "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"]})
                pd.DataFrame(rows).to_csv(out, index=False); print(v, system, seed, rule, flush=True)
    t = pd.DataFrame(rows)
    print(t.groupby(["system", "rule"])[["early7_share", "detected_share", "alert_precision", "fa_per_chiller_month", "time_in_alert"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
