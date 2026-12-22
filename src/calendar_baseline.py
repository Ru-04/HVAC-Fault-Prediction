"""Calendar-rule diagnostic: how predictable are the faults from the calendar alone?  (Phase 2, additive.)

POST-HOC DIAGNOSTIC, NOT A FAULT-PREDICTION METHOD AND NOT PART OF THE FROZEN G3 SELECTION.
The score is "days since the end of the last observed fault episode onset" (the Fault column), i.e. it uses no sensor.
It exists to measure how much of the benchmark can be predicted from the regular spacing of the simulated faults
(13 gaps of 29-52 days on the 18-month chiller). A deployable system could not know when the last fault was this way
for an unseen asset, and on randomised schedules the rule is expected to lose its advantage.

Operating points are chosen on VALIDATION with the project's own `operating_point` (same grid, same k values, same
tie-breaks as for the models) and then applied unchanged to the test period. Nothing is written into existing files.

    python src/calendar_baseline.py                 # prints the table and writes outputs/exp/metrics/calendar_baseline.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import STEPS_PER_DAY, evaluate_alerts, onset_positions, operating_point, row_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exp" / "metrics"


def days_since_last_fault(fault, steps_per_day=STEPS_PER_DAY):
    """Per row: days since the most recent fault row (NaN before the first fault). Uses only past rows."""
    idx = np.arange(len(fault))
    last = np.maximum.accumulate(np.where(fault == 1, idx, -1))
    return np.where(last >= 0, (idx - last) / steps_per_day, np.nan)


def split_arrays(clean_fault, times, label, scored):
    full = days_since_last_fault(clean_fault.to_numpy())
    pos = pd.Series(full, index=clean_fault.index).loc[times].to_numpy()
    flt = clean_fault.loc[times].to_numpy()
    return {"score": pos, "fault": flt, "onsets": onset_positions(flt), "label": label, "scored": scored}


def evaluate(part, threshold, k):
    event, _, state = evaluate_alerts(part["score"], threshold, k, part["fault"], part["onsets"])
    leads = event.pop("leads")
    use = part["scored"] & ~np.isnan(part["score"])
    rows = row_metrics(part["label"][use], part["score"][use], threshold)
    return {"average_precision": float(average_precision_score(part["label"][use], part["score"][use])),
            "roc_auc": float(roc_auc_score(part["label"][use], part["score"][use])),
            "no_skill_ap": float(part["label"][use].mean()), "k": k, "threshold_days": float(threshold),
            **{x: rows[x] for x in ["precision", "recall", "f1"]}, **event, "lead_days": [round(x, 1) if x is not None else None for x in leads]}


def main():
    clean = pd.read_csv(ROOT / "data" / "processed" / "hvac_clean.csv", parse_dates=["Timestamp"]).set_index("Timestamp")
    fault = clean["Fault"].fillna(0)
    val = pd.read_csv(ROOT / "outputs" / "predictions" / "validation_scores.csv", parse_dates=["Timestamp"])
    tst = pd.read_csv(ROOT / "outputs" / "predictions" / "test_predictions.csv", parse_dates=["timestamp"])
    tst = tst[tst["model"] == "XGBoost"]
    parts = {
        "val": split_arrays(fault, pd.DatetimeIndex(val["Timestamp"]), val["label"].fillna(0).to_numpy().astype(int),
                            val["scored"].to_numpy().astype(bool)),
        "test": split_arrays(fault, pd.DatetimeIndex(tst["timestamp"]), tst["label"].fillna(0).to_numpy().astype(int),
                             (tst["scored"] == 1).to_numpy()),
    }
    rows = []
    for budget in [0.5, 1.0]:
        point = operating_point(parts["val"]["score"], parts["val"]["fault"], parts["val"]["onsets"],
                                parts["val"]["label"], parts["val"]["scored"], budget)
        for name, part in parts.items():
            r = evaluate(part, point["threshold"], point["k"])
            rows.append({"budget": budget, "split": name, **r})
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "calendar_baseline.csv", index=False, lineterminator="\n")
    gaps = pd.Series(fault[fault.diff().fillna(0) == 1].index).diff().dt.days.dropna().astype(int).tolist()
    print("days between fault onsets:", gaps)
    print(table[["budget", "split", "threshold_days", "k", "average_precision", "no_skill_ap", "precision", "recall", "f1",
                 "detected", "early", "false_alerts_per_month", "share_of_time_in_alert", "lead_days"]].round(3).to_string())


if __name__ == "__main__":
    main()
