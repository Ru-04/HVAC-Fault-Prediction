"""Brief section 2: are all targets met at once by ONE operating policy?
   python phase3/src/targets.py name [name ...]   ->  phase3/outputs/targets/joint.csv
A policy = (smoothing, threshold, k, close hours). For each policy: timestamp precision and recall of the thresholded score,
alert precision, share of faults warned 7 days early, false alerts per chiller-month.
  envelope  any policy that meets everything with the answers visible (optimistic bound)
  nested    policy chosen on three folds among those meeting everything there, applied to the fourth; if a fold has none,
            the choice falls back to "most early warnings within the false-alert budget"
`name` is rf, xgb, lr, lstm, calendar, hybrid, or a directory under phase3/outputs/oof."""
import sys
import numpy as np, pandas as pd
import p3common as C
import p3run
from phase2 import alerts

T = {"ts_precision": .80, "ts_recall": .60, "alert_precision": .80, "early7_share": .50, "fa": .50}


def load(variant, name):
    return C.scores(variant, name) if name in ("rf", "xgb", "lr", "lstm", "calendar", "hybrid") else p3run.load(variant, name)


def row_counts(us, cl):
    """[combo, unit, (tp, fp, fn)] of the thresholded smoothed score."""
    out = np.zeros((len(cl), len(us), 3))
    cache = {}
    for i, (sm, t, *_) in enumerate(cl):
        if (sm, t) not in cache:
            v = np.zeros((len(us), 3))
            for j, u in enumerate(us):
                m = u["scored"] & ~np.isnan(u["score"]["none"])
                y = u["label"][m] == 1; p = u["score"][sm][m] >= t
                v[j] = ((p & y).sum(), (p & ~y).sum(), (~p & y).sum())
            cache[(sm, t)] = v
        out[i] = cache[(sm, t)]
    return out


def measures(stats, counts, mask):
    s = stats[:, mask].sum(axis=1); c = counts[:, mask].sum(axis=1)
    g = lambda n: s[:, C.col(n)]
    tp, fp, fn = c[:, 0], c[:, 1], c[:, 2]
    true = g("detected") + g("duplicate")
    return pd.DataFrame({"ts_precision": tp / np.maximum(tp + fp, 1), "ts_recall": tp / np.maximum(tp + fn, 1), "alert_precision": true / np.maximum(true + g("false"), 1),
                         "early7_share": g("early") / np.maximum(g("faults"), 1), "fa": g("false") / (g("scored_rows") / 96 / alerts.DAYS_PER_MONTH)})


def meets(m):
    return (m.ts_precision >= T["ts_precision"]) & (m.ts_recall >= T["ts_recall"]) & (m.alert_precision >= T["alert_precision"]) & (m.early7_share >= T["early7_share"]) & (m.fa <= T["fa"])


def main(names):
    out = C.out_dir("targets")
    path = out / "joint.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    for variant in "AB":
        folds = np.array([m["fold"] for m in C.meta(variant)])
        for name in names:
            if any(r["variant"] == variant and r["name"] == name for r in rows):
                continue
            try:
                sc = load(variant, name)
            except FileNotFoundError:
                continue
            us = C.units(variant, sc)
            cl, stats, f1 = C.alert_stats(us, n_thr=60)
            counts = row_counts(us, cl)
            every = np.ones(len(us), bool)
            m = measures(stats, counts, every)
            fa_ok = m.fa <= T["fa"]
            bound = {"variant": variant, "name": name, "mode": "envelope", "policies_meeting_all": int(meets(m).sum()),
                     "best_ts_recall_at_ts_precision_80": float(m.ts_recall[(m.ts_precision >= .8) & fa_ok].max()) if ((m.ts_precision >= .8) & fa_ok).any() else 0.0,
                     "best_early7_at_alert_precision_80": float(m.early7_share[(m.alert_precision >= .8) & fa_ok].max()) if ((m.alert_precision >= .8) & fa_ok).any() else 0.0,
                     "best_early7_within_fa": float(m.early7_share[fa_ok].max()) if fa_ok.any() else 0.0,
                     "best_early7_all_row_targets": float(m.early7_share[(m.ts_precision >= .8) & (m.ts_recall >= .6) & fa_ok].max()) if ((m.ts_precision >= .8) & (m.ts_recall >= .6) & fa_ok).any() else 0.0}
            rows.append(bound)
            tot_s = np.zeros((len(us), len(alerts.STAT))); tot_c = np.zeros((len(us), 3)); qualified = 0
            for k in C.FOLDS:
                tr, te = folds != k, folds == k
                mk = measures(stats, counts, tr)
                ok = np.flatnonzero(meets(mk).to_numpy())
                if len(ok):
                    qualified += 1
                    j = int(ok[np.argmax(mk.early7_share.to_numpy()[ok])])
                else:
                    j = alerts.select(stats, cl, f1, tr, T["fa"])
                if j is None:
                    for c_ in ("faults", "rows", "scored_rows"):
                        tot_s[te, C.col(c_)] = stats[0][te, C.col(c_)]
                    continue
                tot_s[te] = stats[j][te]; tot_c[te] = counts[j][te]
            v = measures(tot_s[None], tot_c[None], every).iloc[0].to_dict()
            rows.append({"variant": variant, "name": name, "mode": "nested", "folds_with_a_qualifying_policy": qualified, **v,
                         "targets_met": int(v["ts_precision"] >= .8) + int(v["ts_recall"] >= .6) + int(v["alert_precision"] >= .8) + int(v["early7_share"] >= .5) + int(v["fa"] <= .5)})
            pd.DataFrame(rows).to_csv(path, index=False)
            print(variant, name, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
