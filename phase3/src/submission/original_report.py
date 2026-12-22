"""Complete metric report for the frozen Original candidate, variants A and B reported separately. Nothing is fitted; nothing is selected.

    python phase3/src/submission/original_report.py A|B   ->  phase3/outputs_submission/metrics/*_<variant>.csv

Parts
  development   the 24 development chillers, out-of-fold (alert setting of each fold chosen on the other three): control forest (53 features), final forest
                (53 + 39 degradation features) with the 14-day and the submitted 7-day alert expiry. Weaker rows are kept.
  confirmation  the seven further Original fleets (pilot, rep1-3, stress, memoryless, irregular_dev) scored by the saved forest with the saved alert rule.
                These were looked at in Phase 2: they are NOT untouched test data. Reported pooled, by group and fleet by fleet.
Metrics: window level (accuracy, precision, recall, F1, F2, average precision, ROC-AUC, specificity), alert level (detection, early warning 7+ days, alert precision,
false alerts per chiller-month, time in alert) and lead time (mean and median over detected faults). Uncertainty: 95 % intervals from resampling whole chillers.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v5"))     # evaluate_core / metrics_core: the definitions that reproduce the Original numbers exactly (parity_check.json)

import numpy as np
import pandas as pd

import frozen_scoring as FS
import evaluate_core as EC

ROOT = FS.ROOT
OUT = ROOT / "phase3" / "outputs_submission" / "metrics"
LABELS = {"control__rf": "control (original RF)", "plus_degradation__rf": "final (RF + degradation features)"}   # labels of the saved Original reports
SUBMITTED = LABELS["plus_degradation__rf"]
BOOT = 2000


def lead_rows(events, label_cols):
    """Mean and median lead time (days) over detected faults, and the share of faults warned 7+ days ahead, with chiller-resampling intervals."""
    rows = []
    rng = np.random.default_rng(2027)
    keys = ["system", "split", "alert_expiry_days"]
    for key, g in events.groupby(keys, dropna=False):
        for group in ["all"] + sorted(g.group.unique()):
            h = g if group == "all" else g[g.group == group]
            chillers = sorted(h.chiller.unique())
            per = {c: h[h.chiller == c] for c in chillers}

            def stats(frame):
                lead = frame.lead_days.dropna()
                return (lead.mean() if len(lead) else np.nan, lead.median() if len(lead) else np.nan, len(lead), len(frame))

            mean, med, n_det, n_all = stats(h)
            boots = [stats(pd.concat([per[chillers[i]] for i in rng.integers(0, len(chillers), len(chillers))])) for _ in range(BOOT)] if len(chillers) >= 5 else []
            row = dict(zip(keys, key)) | {"group": group, "chillers": len(chillers), "faults": n_all, "detected": n_det, "lead_mean_days": mean, "lead_median_days": med}
            if boots:
                b = np.array([[x[0], x[1]] for x in boots], float)
                row |= {"lead_mean_lo": np.nanpercentile(b[:, 0], 2.5), "lead_mean_hi": np.nanpercentile(b[:, 0], 97.5),
                        "lead_median_lo": np.nanpercentile(b[:, 1], 2.5), "lead_median_hi": np.nanpercentile(b[:, 1], 97.5)}
            rows.append(row)
    return pd.DataFrame(rows)


def development(variant):
    events_dir = ROOT / "data" / "fleet_v3" / "development" / f"variant_{variant}"
    win, alr, evs = EC.dev_nested(variant, events_dir, LABELS)
    return pd.DataFrame(win), pd.DataFrame(alr), pd.DataFrame(evs)


def confirmation(variant):
    rule = FS.frozen_rule(variant)
    scored = FS.score_sets(variant, tuple(FS.CONFIRMATION_GROUP), FS.CONFIRMATION_GROUP)
    events_dir_of = lambda st: ROOT / "data" / "fleet_v3" / st / f"variant_{variant}"
    label = {"final": SUBMITTED}
    win, alr, evs, per = EC.fleet_rows({"final": scored}, {"final": {7: rule}}, label, "confirmation fleets (not untouched)", "frozen rule", events_dir_of, expiries=(7,))
    by_fleet = []
    for st in FS.CONFIRMATION_GROUP:
        part = [c for c in scored if c["set"] == st]
        w, a, e, _ = EC.fleet_rows({"final": part}, {"final": {7: rule}}, label, f"fleet {st}", "frozen rule", events_dir_of, expiries=(7,))
        by_fleet += [{**r, "fleet": st} for r in a if r["group"] == "all"]
        by_fleet[-1].update({k: v for k, v in w[0].items() if k in ("accuracy", "precision", "recall", "f1", "average_precision_pooled", "roc_auc_pooled", "prevalence")})
    return pd.DataFrame(win), pd.DataFrame(alr), pd.DataFrame(evs), pd.DataFrame(by_fleet), scored


def reproducibility(variant, scored, dev_win):
    """The saved Original numbers and the saved predictions must be reproduced by this code."""
    saved = pd.read_csv(ROOT / "phase3" / "outputs_v4" / "metrics" / f"window_dev_original_{variant}.csv")
    fields = ["TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1", "average_precision_pooled", "roc_auc_pooled"]
    merged = dev_win.merge(saved, on=["system", "alert_expiry_days", "group", "threshold_kind"], suffixes=("_new", "_saved"))
    dev_diff = max(float(np.nanmax(np.abs(merged[f + "_new"].to_numpy(float) - merged[f + "_saved"].to_numpy(float)))) for f in fields)
    worst = 0.0
    for st in FS.CONFIRMATION_GROUP:
        saved_pred = pd.read_csv(ROOT / "phase3" / "outputs" / "predictions" / f"predictions_{variant}_{st}.csv.gz")
        for c in (c for c in scored if c["set"] == st):
            s = saved_pred[saved_pred.chiller == c["chiller"]]
            a, b = c["score"], s.score.to_numpy(float)
            assert len(a) == len(b), (st, c["chiller"], len(a), len(b))
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return {"development_rows_compared": len(merged), "largest_difference_vs_saved_development_metrics": dev_diff, "largest_score_difference_vs_saved_predictions": worst}


def main(variant):
    OUT.mkdir(parents=True, exist_ok=True)
    dev_win, dev_alr, dev_ev = development(variant)
    cf_win, cf_alr, cf_ev, by_fleet, scored = confirmation(variant)
    repro = reproducibility(variant, scored, dev_win)
    dev_ev["group"] = dev_ev["group"].astype(str)
    leads = pd.concat([lead_rows(dev_ev, None), lead_rows(cf_ev, None)], ignore_index=True)
    for name, frame in (("window_dev", dev_win), ("alert_dev", dev_alr), ("events_dev", dev_ev), ("window_confirm", cf_win), ("alert_confirm", cf_alr),
                        ("events_confirm", cf_ev), ("by_fleet_confirm", by_fleet), ("lead_times", leads)):
        frame.assign(variant=variant).to_csv(OUT / f"{name}_{variant}.csv", index=False)
    (OUT / f"reproducibility_{variant}.json").write_text(json.dumps(repro, indent=1))
    print(variant, json.dumps(repro))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("A", "B"):
        sys.exit("usage: original_report.py A|B")
    main(sys.argv[1])
