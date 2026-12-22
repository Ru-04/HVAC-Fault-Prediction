"""P16 on shortlisted score sets: alert expiry and duplicate-alert suppression, with the same nested protocol as p16_alerts.py.
   python phase3/src/p16_candidate.py A|B name [name ...]   ->  phase3/outputs/p16/candidate_{A,B}.csv
`name` is anything ci.scores_of understands (rf, xgb, plus_degradation__rf, ew__xgb, EVENT__lstm, ensemble_final__mean ...).
Rules: absolute (control), expiry7, cooldown, hysteresis. Settings are chosen on three folds and applied to the fourth."""
import sys
import numpy as np, pandas as pd
import p3common as C
import p3run
import p16_alerts as P
import ci
from phase2 import alerts

DAY = 96


def main(variant, names):
    out = C.out_dir("p16") / f"candidate_{variant}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    have = {(r["name"], r["rule"]) for r in rows}
    folds = np.array([m["fold"] for m in C.meta(variant)])
    for name in names:
        raw = ci.scores_of(variant, "", name)
        us = C.units(variant, raw)
        cl = P.grid(us)
        key = [(c[0], c[1], c[3], c[4]) for c in cl]
        f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
        for mode in ("absolute", "expiry7", "cooldown", "hysteresis"):
            if (name, mode) in have:
                continue
            above_of = (lambda u, sm, hi, lo: P.hysteresis(u["score"][sm], hi, lo)) if mode == "hysteresis" else (lambda u, sm, hi, lo: np.nan_to_num(u["score"][sm], nan=-np.inf) >= hi)
            stats = P.stats_custom(us, cl, above_of, cooldown=7 * DAY if mode == "cooldown" else 0, expire=7 * DAY if mode == "expiry7" else None)
            for b in p3run.BUDGETS:
                tot, _ = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, key, f1, m, b))
                d = C.describe(tot)
                rows.append({"variant": variant, "name": name, "rule": mode, "budget": b, "faults": int(d["events"]), "detected": int(d["detected"]), "early7": int(d["early"]),
                             "early7_share": d["early_share"], "detected_share": d["detected_share"], "alert_precision": d["alert_precision"],
                             "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"], "alerts": int(d["alerts"]),
                             "duplicate_alerts": int(d["duplicate_alerts"])})
            pd.DataFrame(rows).to_csv(out, index=False)
            print(variant, name, mode, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
