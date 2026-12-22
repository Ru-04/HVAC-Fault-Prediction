"""Paired bootstrap over the 24 development chillers (2000 resamples) of the share of faults warned 7+ days early, seed-42 scores, nested alert settings fixed.
   python phase3/src/ci_expiry.py  ->  phase3/outputs/report/intervals_expiry.csv"""
import numpy as np, pandas as pd
import p3common as C, p3run
import p16_alerts as P
from phase2 import alerts

DAY = 96
rng = np.random.default_rng(7)
above = lambda u, sm, hi, lo: np.nan_to_num(u["score"][sm], nan=-np.inf) >= hi
rows = []
for v in "AB":
    folds = np.array([m["fold"] for m in C.meta(v)])
    per = {}
    for system, sc in (("original", C.scores(v, "rf")), ("final", p3run.load(v, "plus_degradation__rf"))):
        us = C.units(v, sc); cl = P.grid(us); key = [(c[0], c[1], c[3], c[4]) for c in cl]
        f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
        for rule, expire in (("14", None), ("7", 7 * DAY)):
            stats = P.stats_custom(us, cl, above, cooldown=0, expire=expire)
            _, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, key, f1, m, .5))
            per[(system, rule)] = np.array([P.stats_custom([u], [tuple(chosen[int(k)])], above, expire=expire)[0, 0] for u, k in zip(us, folds)])
    I = {n: alerts.STAT.index(n) for n in ("faults", "detected", "early")}
    print(v, {k: round(float(a[:, I["early"]].sum() / a[:, I["faults"]].sum()), 3) for k, a in per.items()})
    idx = rng.integers(0, 24, size=(2000, 24))
    share = lambda a: a[idx][:, :, I["early"]].sum(1) / np.maximum(a[idx][:, :, I["faults"]].sum(1), 1)
    for a, b in ((("final", "7"), ("final", "14")), (("final", "7"), ("original", "14")), (("final", "7"), ("original", "7")), (("final", "14"), ("original", "14"))):
        d = share(per[a]) - share(per[b]); pt = per[a][:, I["early"]].sum() / per[a][:, I["faults"]].sum() - per[b][:, I["early"]].sum() / per[b][:, I["faults"]].sum()
        rows.append({"variant": v, "comparison": f"{a[0]}, {a[1]}-day expiry minus {b[0]}, {b[1]}-day expiry", "difference": pt, "lo": np.quantile(d, .025), "hi": np.quantile(d, .975)})
t = pd.DataFrame(rows); t.to_csv(C.out_dir("report") / "intervals_expiry.csv", index=False); print(t.round(3).to_string(index=False))
