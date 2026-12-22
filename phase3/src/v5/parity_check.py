"""Do the V5 evaluation functions reproduce the saved Original and V4 numbers? They run here on the ORIGINAL development out-of-fold scores (original
paths, no V5 redirect) and are compared with phase3/outputs_v4/metrics/{window,alert}_dev_original_<variant>.csv, which the earlier report was built from.

    python phase3/src/v5/parity_check.py     ->  phase3/outputs_v5/parity_check.json  (exit code 1 if any point estimate differs)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for sub in ("src", "experiments/evaluation", "experiments/training", "phase3/src"):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import evaluate_core as EC

LABELS = {"control__rf": "control (original RF)", "plus_degradation__rf": "final (RF + degradation features)"}
WINDOW_FIELDS = ["TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "specificity", "fpr", "fnr", "f1", "f2", "average_precision_pooled", "roc_auc_pooled", "average_precision_fold_mean"]
ALERT_FIELDS = ["fault_events", "events_detected", "true_alerts", "false_alerts", "fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month", "time_in_alert"]


def compare(new, saved, keys, fields):
    merged = new.merge(saved, on=keys, suffixes=("_v5code", "_saved"))
    worst = 0.0
    for f in fields:
        a, b = merged[f + "_v5code"].to_numpy(float), merged[f + "_saved"].to_numpy(float)
        worst = max(worst, float(np.nanmax(np.abs(a - b))))
    return len(merged), worst


def main():
    report = {}
    for variant in ("A", "B"):
        win, alr, _ = EC.dev_nested(variant, ROOT / "data" / "fleet_v3" / "development" / f"variant_{variant}", LABELS)
        win, alr = pd.DataFrame(win), pd.DataFrame(alr)
        saved_w = pd.read_csv(ROOT / "phase3" / "outputs_v4" / "metrics" / f"window_dev_original_{variant}.csv")
        saved_a = pd.read_csv(ROOT / "phase3" / "outputs_v4" / "metrics" / f"alert_dev_original_{variant}.csv")
        wkeys, akeys = ["system", "alert_expiry_days", "group", "threshold_kind"], ["system", "alert_expiry_days", "group"]
        n_w, worst_w = compare(win, saved_w, wkeys, WINDOW_FIELDS)
        n_a, worst_a = compare(alr, saved_a, akeys, ALERT_FIELDS)
        report[variant] = {"window_rows_compared": n_w, "largest_window_difference": worst_w, "alert_rows_compared": n_a, "largest_alert_difference": worst_a}
    report["identical_to_1e-9"] = all(v["largest_window_difference"] < 1e-9 and v["largest_alert_difference"] < 1e-9 for v in report.values())
    out = ROOT / "phase3" / "outputs_v5" / "parity_check.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["identical_to_1e-9"] else 1)


if __name__ == "__main__":
    main()
