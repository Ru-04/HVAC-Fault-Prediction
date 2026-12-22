"""Brief section 11: what are the false positives?  Simulator metadata is used to NAME them, never to train or filter.
   python phase3/src/fp_categories.py  ->  phase3/outputs/fp/categories.csv
For each listed score set, variants A and B: false-positive rows at the F1 threshold and false alerts at the nested .5 setting,
each assigned to the first matching cause, next to that cause's share of all negative rows."""
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve
import p3common as C
import p3run
from phase2 import alerts

DAY = 96
ORDER = ("degradation beyond 14 days", "recovery after a fault", "false precursor", "temporary efficiency or capacity dip", "sudden load or occupancy change",
         "heatwave", "setpoint change", "vibration spike", "sensor bias", "none of these")
KIND = {"false precursor": ("false_precursor",), "temporary efficiency or capacity dip": ("efficiency_dip", "capacity_dip"),
        "sudden load or occupancy change": ("sudden_demand", "high_occupancy"), "heatwave": ("heatwave",), "setpoint change": ("setpoint_change",),
        "vibration spike": ("vibration_spike",), "sensor bias": ("sensor_bias",)}


def causes(variant):
    """Per unit: index into ORDER for every row of the validation segment."""
    chillers = C.fleet.load_set("development", variant, "P0")
    out = []
    for m in C.meta(variant):
        t = m["times"]; code = np.full(m["n"], len(ORDER) - 1)
        masks = {name: np.zeros(m["n"], bool) for name in ORDER[:-1]}
        for e in chillers[m["cid"]]["events"].itertuples():
            masks[ORDER[0]] |= np.asarray((t >= e.degradation_start) & (t < e.onset - pd.Timedelta(days=14)))
            masks[ORDER[1]] |= np.asarray((t >= e.fault_end) & (t < e.recovery_end + pd.Timedelta(days=7)))
        d = pd.read_csv(C.ROOT / f"data/fleet_v3/development/variant_{variant}/{m['cid']}/metadata/disturbances.csv", parse_dates=["start", "end"])
        for name, kinds in KIND.items():
            after = pd.Timedelta(hours=24)                 # trailing 24 h features still hold a passing disturbance
            for x in d[d.kind.isin(kinds)].itertuples():
                masks[name] |= np.asarray((t >= x.start) & (t <= x.end + after))
        for i in range(len(ORDER) - 2, -1, -1):
            code[masks[ORDER[i]]] = i
        out.append(code)
    return out


def table(variant, label, scores, code):
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    us = C.units(variant, scores)
    fp = np.zeros(len(ORDER)); neg = np.zeros(len(ORDER)); false = np.zeros(len(ORDER))
    full = [(m["label"][14][m["scored"][14] & ~np.isnan(s)].astype(int), s[m["scored"][14] & ~np.isnan(s)], c[m["scored"][14] & ~np.isnan(s)]) for m, s, c in zip(meta, scores, code)]
    for k in C.FOLDS:
        tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        pr, rc, th = precision_recall_curve(np.concatenate([full[i][0] for i in tr]), np.concatenate([full[i][1] for i in tr]))
        t = th[int(np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-12))[:-1]))]
        for i in te:
            y, s, c = full[i]
            fp += np.bincount(c[(s >= t) & (y == 0)], minlength=len(ORDER)); neg += np.bincount(c[y == 0], minlength=len(ORDER))
    cl, stats, f1 = C.alert_stats(us)
    _, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, .5))
    for u, c, k in zip(us, code, folds):
        cfg = chosen[int(k)]
        if cfg is None:
            continue
        starts = alerts.evaluate_unit(u, cfg[1], cfg[2], cfg[3], cfg[0], want_leads=True)[2]
        for a in starts:
            if u["fault"][a] != 1 and not any(0 < o - a <= u["H"] for o in u["onsets"]) and a + u["H"] <= u["n"]:
                false[c[a]] += 1
    return [{"variant": variant, "scores": label, "cause": name, "false_positive_rows": int(fp[i]), "share_of_false_positive_rows": fp[i] / fp.sum(),
             "share_of_all_negative_rows": neg[i] / neg.sum(), "false_positive_rate_in_cause": fp[i] / max(neg[i], 1), "false_alerts": int(false[i]),
             "share_of_false_alerts": false[i] / max(false.sum(), 1)} for i, name in enumerate(ORDER)]


def main(extra=()):
    out = C.out_dir("fp")
    rows = []
    for v in "AB":
        code = causes(v)
        for label in ("rf", "xgb", "lstm"):
            rows += table(v, label, C.scores(v, label), code)
        for name in extra:
            if (C.OUT / "oof" / v / name / "fold3.joblib").exists():
                rows += table(v, name, p3run.load(v, name), code)
        pd.DataFrame(rows).to_csv(out / "categories.csv", index=False)
        print(v, "done", flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
