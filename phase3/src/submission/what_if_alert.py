"""Live parameter-change demonstration: change the alert rule and see the effect, with nothing written to disk and the frozen model untouched.

    python phase3/src/submission/what_if_alert.py --variant A                          frozen rule against itself (sanity check)
    python phase3/src/submission/what_if_alert.py --variant A --threshold 0.5 --k 48   a higher threshold
    python phase3/src/submission/what_if_alert.py --variant A --expiry 14              the older 14-day expiry
    python phase3/src/submission/what_if_alert.py --variant A --close-hours 24 --k 16  faster to open, faster to close

It re-applies an alert rule to the saved scores of two NON-sealed fleets (pilot: regular schedule, irregular_dev: irregular schedule; saved by the rehearsal run). The forest is not
refitted and the sealed final-test predictions are never used for such experiments. Rule: open after K consecutive rows at or above the threshold, close after H hours below, notify again
after E days if still open.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v5"))

import joblib
import pandas as pd

import frozen_scoring as FS
import evaluate_core as EC

ROOT = FS.ROOT
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)


def run(variant, rule, containers):
    events_dir_of = lambda st: ROOT / "data" / "fleet_v3" / st / f"variant_{variant}"
    win, alr, _, _ = EC.fleet_rows({"x": containers}, {"x": {rule["expiry_days"]: rule}}, {"x": "rule"}, "what-if", "manual", events_dir_of, expiries=(rule["expiry_days"],))
    rows = {}
    for w, a in zip(win, alr):
        rows[a["group"]] = {"precision (rows)": w["precision"], "recall (rows)": w["recall"], "detection": a["fault_detection"], "warned 7+ d": a["early_warning_ge7d"],
                            "alert precision": a["alert_precision"], "false alerts / chiller-month": a["false_alerts_per_chiller_month"], "time in alert": a["time_in_alert"]}
    return pd.DataFrame(rows).T.round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["A", "B"], required=True)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--k", type=int, help="consecutive 15-minute rows at or above the threshold")
    ap.add_argument("--close-hours", type=float)
    ap.add_argument("--expiry", type=int, help="days before a still-open alert notifies again")
    a = ap.parse_args()
    containers = joblib.load(ROOT / "phase3" / "outputs_submission" / "rehearsal" / f"scored_{a.variant}.joblib")
    frozen = FS.frozen_rule(a.variant)
    new = {**frozen, **{k: v for k, v in (("threshold", a.threshold), ("consecutive_rows", a.k), ("close_hours", a.close_hours), ("expiry_days", a.expiry)) if v is not None}}
    print("frozen rule:", frozen, "\nrule tried :", new, "\n(non-sealed fleets pilot + irregular_dev; nothing is saved)\n")
    print("FROZEN\n", run(a.variant, frozen, containers), "\n\nTRIED\n", run(a.variant, new, containers))


if __name__ == "__main__":
    main()
