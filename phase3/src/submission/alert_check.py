"""Is any further alert optimisation justified? Development out-of-fold data only; the frozen candidate is not modified.

    python phase3/src/submission/alert_check.py A|B   ->  phase3/outputs_submission/alert_check/<variant>.{csv,json}

The question is fixed BEFORE running (criteria below are written to criteria.json with a time stamp on the first call and never edited):
  candidates   alert expiry of 3, 5, 7 (deployed), 10 and 14 days. Everything else about the alert (smoothing, threshold, number of consecutive rows, closing time) is
               searched inside each candidate in exactly the same nested way as for the deployed rule (4 chiller-group folds, 0.5 false alerts per chiller-month).
  evidence     paired bootstrap over the 24 development chillers (4000 resamples) of candidate minus deployed.
  A change is justified only if, in BOTH variants, the candidate (a) raises the share of faults warned 7+ days ahead by at least 0.03 with a bootstrap interval that
  excludes 0, (b) keeps false alerts per chiller-month at or below 0.55, (c) loses at most 0.02 of fault detection and (d) does not lower alert precision.
Held-out fleets are NOT used: they cannot be used to choose an alert setting without ceasing to be held out.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v5"))

import numpy as np
import pandas as pd

import frozen_scoring as FS          # sets sys.path for the project modules
import evaluate_core as EC
import p3common as C
import p16_alerts as P16
from phase2 import alerts

ROOT = FS.ROOT
OUT = ROOT / "phase3" / "outputs_submission" / "alert_check"
EXPIRIES = (3, 5, 7, 10, 14)
DEPLOYED = 7
BOOT = 4000
CRITERIA = {"candidates_expiry_days": list(EXPIRIES), "deployed": DEPLOYED, "min_early7_gain": 0.03, "max_false_alerts_per_chiller_month": 0.55, "max_detection_loss": 0.02,
            "alert_precision_must_not_fall": True, "must_hold_in_both_variants": True, "bootstrap": f"{BOOT} resamples of the 24 development chillers", "data": "development out-of-fold only"}


def measures(stat):
    ix = {k: alerts.STAT.index(k) for k in alerts.STAT}
    t = stat.sum(-2)
    true = t[..., ix["detected"]] + t[..., ix["duplicate"]]
    return {"fault_detection": t[..., ix["detected"]] / t[..., ix["faults"]], "early_warning_ge7d": t[..., ix["early"]] / t[..., ix["faults"]],
            "alert_precision": true / (true + t[..., ix["false"]]), "false_alerts_per_chiller_month": t[..., ix["false"]] / (t[..., ix["scored_rows"]] / 96 / alerts.DAYS_PER_MONTH)}


def main(variant):
    OUT.mkdir(parents=True, exist_ok=True)
    crit = OUT / "criteria.json"
    if not crit.exists():
        crit.write_text(json.dumps({"declared": time.strftime("%Y-%m-%d %H:%M:%S"), **CRITERIA}, indent=1))
    us = C.units(variant, EC.dev_scores(variant, "plus_degradation__rf"))
    folds = np.array([m["fold"] for m in C.meta(variant)])
    cl = P16.grid(us)
    key = [(c[0], c[1], c[3], c[4]) for c in cl]
    f1 = alerts.f1_table(us, [(c[0], c[1]) for c in cl])
    totals = {}
    for expiry in EXPIRIES:
        stats = P16.stats_custom(us, cl, EC.K.above_fn, cooldown=0, expire=expiry * 96)
        totals[expiry], _ = C.nested(cl, stats, folds, lambda st, mask: alerts.select(st, key, f1, mask, EC.BUDGET))
    rng = np.random.default_rng(31)
    picks = rng.integers(0, len(us), (BOOT, len(us)))
    base_point, base_boot = measures(totals[DEPLOYED]), measures(totals[DEPLOYED][picks])
    rows = []
    for expiry in EXPIRIES:
        point, boot = measures(totals[expiry]), measures(totals[expiry][picks])
        row = {"variant": variant, "alert_expiry_days": expiry, "deployed": expiry == DEPLOYED}
        for k, v in point.items():
            diff = boot[k] - base_boot[k]
            row |= {k: float(v), k + "_minus_deployed": float(v - base_point[k]), k + "_diff_lo": float(np.nanpercentile(diff, 2.5)), k + "_diff_hi": float(np.nanpercentile(diff, 97.5))}
        row["meets_criteria_in_this_variant"] = bool(expiry != DEPLOYED and row["early_warning_ge7d_minus_deployed"] >= CRITERIA["min_early7_gain"] and row["early_warning_ge7d_diff_lo"] > 0
                                                     and row["false_alerts_per_chiller_month"] <= CRITERIA["max_false_alerts_per_chiller_month"]
                                                     and row["fault_detection_minus_deployed"] >= -CRITERIA["max_detection_loss"] and row["alert_precision_minus_deployed"] >= 0)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"{variant}.csv", index=False)
    print(pd.DataFrame(rows)[["alert_expiry_days", "fault_detection", "early_warning_ge7d", "early_warning_ge7d_minus_deployed", "early_warning_ge7d_diff_lo",
                              "early_warning_ge7d_diff_hi", "alert_precision", "false_alerts_per_chiller_month", "meets_criteria_in_this_variant"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("A", "B"):
        sys.exit("usage: alert_check.py A|B")
    main(sys.argv[1])
