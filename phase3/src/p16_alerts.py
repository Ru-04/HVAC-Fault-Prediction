"""P16 (causal alert rules) and P17 (calibration) on the SAVED Phase 2 out-of-fold scores.
   python phase3/src/p16_alerts.py A  ->  phase3/outputs/p16/{alerts,calibration}_A.csv
Score transforms use only the chiller's own earlier scores: the reference window is the 30 days that ended 14 days ago; until
it holds 7 days of scores the transform falls back to the typical value of the other folds. Rules tried, each on its own:
  absolute   the Phase 2 rule family (control)
  shift      score minus own reference median
  robust_z   (score - median) / spread of own reference
  hysteresis opens above the threshold, stays on above a lower level (two quantile steps below)
  cooldown   no new alert for 7 days after one closes
  expiry7    an alert expires after 7 days instead of 14 (a still-high score notifies again)
  rank       equipment-specific threshold: the score's percentile among the chiller's own reference-window scores
  condition  operating-condition adjustment: score minus the typical score for that outdoor-temperature and load bin
             (bins and typical values from the other folds)
Settings are chosen on three folds and applied to the fourth."""
import sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score as AP, brier_score_loss
import p3common as C
import p3run
from evaluation import score_notifications
from phase2 import alerts

DAY = 96
WIN, LAG, MIN = 30 * DAY, 14 * DAY, 7 * DAY


def transform(score, mode, fallback):
    """fallback = (median, spread) from the calibration folds."""
    s = pd.Series(score)
    roll = s.rolling(WIN, min_periods=MIN)
    med = roll.median().shift(LAG).fillna(fallback[0])
    if mode == "shift":
        return (s - med).to_numpy(dtype="float32")
    dev = (s - roll.median()).abs()
    spread = (1.4826 * dev.rolling(WIN, min_periods=MIN).median().shift(LAG)).fillna(fallback[1])
    return ((s - med) / np.maximum(spread, fallback[1] * .25)).to_numpy(dtype="float32")


def rank(score, fallback_sorted):
    """Percentile of each score within the chiller's own scores of the 30 days that ended 14 days ago (updated daily)."""
    s = np.asarray(score, dtype=float)
    out = np.full(len(s), np.nan, dtype="float32")
    for start in range(0, len(s), DAY):
        ref = s[max(start - LAG - WIN, 0): max(start - LAG, 0)]
        ref = np.sort(ref[~np.isnan(ref)])
        if len(ref) < MIN:
            ref = fallback_sorted
        day = s[start:start + DAY]
        out[start:start + DAY] = np.where(np.isnan(day), np.nan, np.searchsorted(ref, day, side="right") / len(ref))
    return out


def condition_adjusted(scores, meta, conditions, folds):
    """score - median score of the same (outdoor temperature, load) quintile cell among the other folds' scored rows."""
    out = [None] * len(scores)
    for k in C.FOLDS:
        tr = np.flatnonzero(folds != k)
        ok = [meta[i]["scored"][14] & ~np.isnan(scores[i]) for i in tr]
        x = np.vstack([conditions[i][m] for i, m in zip(tr, ok)]); y = np.concatenate([scores[i][m] for i, m in zip(tr, ok)])
        edges = [np.nanquantile(x[:, j], [.2, .4, .6, .8]) for j in range(2)]
        cell = lambda c: np.digitize(c[:, 0], edges[0]) * 5 + np.digitize(c[:, 1], edges[1])
        cx = cell(x); overall = np.median(y)
        typical = np.array([np.median(y[cx == c]) if (cx == c).any() else overall for c in range(25)])
        for i in np.flatnonzero(folds == k):
            out[i] = (scores[i] - typical[cell(conditions[i])]).astype("float32")
    return out


def hysteresis(s, hi, lo):
    """True from the row the score reaches `hi` until it falls below `lo`. Causal."""
    s = np.nan_to_num(s, nan=-np.inf)
    up, down = s >= hi, s < lo
    idx = np.arange(len(s))
    return np.maximum.accumulate(np.where(up, idx, -1)) > np.maximum.accumulate(np.where(down, idx, -1))


def with_cooldown(above, k, close_after, expire_after, cooldown):
    """alert_state with a pause after each alert closes."""
    n = len(above); row = np.arange(n)
    run_above = row - np.maximum.accumulate(np.where(above, -1, row))
    run_below = row - np.maximum.accumulate(np.where(above, row, -1))
    can_open, can_close = np.flatnonzero(run_above >= k), np.flatnonzero(run_below >= close_after)
    starts, state, pos = [], np.zeros(n, bool), 0
    while True:
        i = np.searchsorted(can_open, pos)
        if i == len(can_open):
            return starts, state
        a = int(can_open[i]); j = np.searchsorted(can_close, a + 1)
        end = min(int(can_close[j]) if j < len(can_close) else n, a + expire_after)
        starts.append(a); state[a:end] = True
        pos = end + cooldown


def stats_custom(us, combos, above_of, cooldown=0, expire=None):
    out = np.zeros((len(combos), len(us), len(alerts.STAT)))
    for i, c in enumerate(combos):
        sm, hi, lo, k, close = c
        for j, u in enumerate(us):
            above = above_of(u, sm, hi, lo)
            starts, state = with_cooldown(above, k, int(close * 4), expire or u["H"], cooldown)
            r = score_notifications(starts, u["onsets"], u["fault"], horizon=u["H"])
            early = sum(1 for x in r["leads"] if x is not None and x >= u["hd"] / 2)
            out[i, j] = [r["faults"], r["detected"], early, r["false_alerts"], r["duplicate_alerts"], u["n"], int(state.sum()), r["alerts"], u["n_scored"]]
    return out


def grid(us, n=30):
    """(smoothing, threshold, lower level, k, close hours); lower level = the threshold two grid steps down."""
    out = []
    for sm in alerts.SMOOTH:
        v = np.concatenate([u["score"][sm][u["scored"]] for u in us]); v = v[~np.isnan(v)]
        t = np.unique(np.quantile(v, np.linspace(.5, .999, n)))
        out += [(sm, t[i], t[max(i - 2, 0)], k, c) for i in range(len(t)) for k in alerts.KS for c in alerts.CLOSE_H]
    return out


def main(variant):
    out = C.out_dir("p16")
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    rows, cal_rows, curve_rows = [], [], []
    chillers = C.fleet.load_set("development", variant, "P0")
    conditions = [chillers[m["cid"]]["data"][["Outdoor_Temp_C", "Chiller_Load_%"]].reindex(m["times"]).to_numpy(float) for m in meta]
    for kind in C.KINDS:
        raw = C.scores(variant, kind)
        rs = C.rows(variant, raw)
        typical = {}
        for k in C.FOLDS:
            v = np.concatenate([rs[i][1] for i in np.flatnonzero(folds != k)])
            typical[k] = (float(np.median(v)), float(1.4826 * np.median(np.abs(v - np.median(v)))))
        reference = {k: np.sort(np.concatenate([rs[i][1] for i in np.flatnonzero(folds != k)])) for k in C.FOLDS}
        for mode in ("absolute", "shift", "robust_z", "rank", "condition", "hysteresis", "cooldown", "expiry7"):
            if mode in ("shift", "robust_z"):
                sc = [transform(s, mode, typical[m["fold"]]) for s, m in zip(raw, meta)]
            elif mode == "rank":
                sc = [rank(s, reference[m["fold"]]) for s, m in zip(raw, meta)]
            elif mode == "condition":
                sc = condition_adjusted(raw, meta, conditions, folds)
            else:
                sc = raw
            us = C.units(variant, sc)
            cl = grid(us)
            if mode == "hysteresis":
                above_of = lambda u, sm, hi, lo: hysteresis(u["score"][sm], hi, lo)
            else:
                above_of = lambda u, sm, hi, lo: np.nan_to_num(u["score"][sm], nan=-np.inf) >= hi
            stats = stats_custom(us, cl, above_of, cooldown=7 * DAY if mode == "cooldown" else 0, expire=7 * DAY if mode == "expiry7" else None)
            f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
            f1c = {(c[0], c[1]): f1[(c[0], c[1])] for c in cl}
            key = [(c[0], c[1], c[3], c[4]) for c in cl]
            for b in p3run.BUDGETS:
                tot, _ = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, key, f1c, m, b))
                d = C.describe(tot)
                rows.append({"variant": variant, "model": kind, "rule": mode, "budget": b, "faults": int(d["events"]), "detected": int(d["detected"]), "early7": int(d["early"]),
                             "early7_share": d["early_share"], "detected_share": d["detected_share"], "alert_precision": d["alert_precision"],
                             "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"], "alerts": int(d["alerts"]),
                             "duplicate_alerts": int(d["duplicate_alerts"]), "mean_alert_days": float(tot[:, C.col("alert_rows")].sum() / DAY / max(d["alerts"], 1))})
            pd.DataFrame(rows).to_csv(out / f"alerts_{variant}.csv", index=False)
            print(variant, kind, mode, "done", flush=True)
        # ---- P17 calibration fitted on the other folds
        sig = p3run.calibrate(rs, folds)
        iso = [None] * len(rs)
        for k in C.FOLDS:
            tr = np.flatnonzero(folds != k)
            m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(np.concatenate([rs[i][1] for i in tr]), np.concatenate([rs[i][0] for i in tr]))
            for i in np.flatnonzero(folds == k):
                iso[i] = m.predict(rs[i][1])
        y = np.concatenate([r[0] for r in rs])
        base = np.concatenate([np.full(len(rs[i][0]), np.concatenate([rs[j][0] for j in np.flatnonzero(folds != folds[i])]).mean()) for i in range(len(rs))])
        for name, p in (("raw", np.concatenate([r[1] for r in rs])), ("sigmoid", np.concatenate(sig)), ("isotonic", np.concatenate(iso)), ("constant_prevalence", base)):
            cal_rows.append({"variant": variant, "model": kind, "calibration": name, "brier": brier_score_loss(y, p), "ece": p3run.ece(y, p), "ap_pooled": AP(y, p)})
            edge = np.clip((p * 10).astype(int), 0, 9)
            curve_rows += [{"variant": variant, "model": kind, "calibration": name, "bin": b, "rows": int((edge == b).sum()),
                            "predicted": float(p[edge == b].mean()), "observed": float(y[edge == b].mean())} for b in range(10) if (edge == b).any()]
        pd.DataFrame(cal_rows).to_csv(out / f"calibration_{variant}.csv", index=False)
        pd.DataFrame(curve_rows).to_csv(out / f"reliability_{variant}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
