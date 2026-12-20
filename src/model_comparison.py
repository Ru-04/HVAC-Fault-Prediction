"""Write docs/model_comparison.md: tables come from the saved result files, the commentary is written here.

    python src/model_comparison.py

Run after evaluate.py (test, and stress once it exists) and analyse_errors.py.
"""

import json

import pandas as pd

from modeling import MODELS, ROOT

METRICS = ROOT / "outputs" / "metrics"
NAMES = {"rf|all": "Random Forest", "xgb|all": "XGBoost", "lstm|all": "LSTM", "vibration threshold": "Vibration rule",
         "COP threshold": "COP rule", "supply temperature threshold": "Supply temp. rule",
         "output per load threshold": "Output/load rule", "always alert": "Always alert",
         "fixed schedule": "Fixed schedule"}


def markdown(frame):
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def number(value, digits=2):
    if pd.isna(value):
        return "-"
    return f"{value:.{digits}f}"


def count(value):
    if pd.isna(value):
        return "-"
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.2f}"


def percent(value):
    return "-" if pd.isna(value) else f"{100 * value:.0f}%"


def main_rows(results, budget):
    part = results[results["budget"] == budget].set_index("approach")
    return [(label, part.loc[key]) for key, label in NAMES.items() if key in part.index]


def row_table(results, budget):
    return markdown(pd.DataFrame([{
        "Approach": label, "AP": number(r["average_precision"], 3), "Precision": number(r["precision"]),
        "Recall": number(r["recall"]), "F1": number(r["f1"]), "False positive rate": number(r["false_positive_rate"]),
        "Train s": number(r["train_seconds"], 1), "Predict s": number(r["predict_seconds"], 2),
    } for label, r in main_rows(results, budget) if label != "Fixed schedule"]))


def event_table(results, budget):
    return markdown(pd.DataFrame([{
        "Approach": label, "Detected": count(r["detected"]), "Early (7 d+)": count(r["early"]),
        "Late": count(r["late"]), "Missed": count(r["missed"]), "Mean lead d": number(r["mean_lead_days"], 1),
        "Median lead d": number(r["median_lead_days"], 1), "False alerts / month": number(r["false_alerts_per_month"]),
        "True": count(r["true_alerts"]), "False": count(r["false_alerts"]), "Duplicate": count(r["duplicate_alerts"]),
        "Undetermined": count(r["undetermined_alerts"]), "Time in alert": percent(r["share_of_time_in_alert"]),
    } for label, r in main_rows(results, budget)]))


def fault_table(per_fault, budget):
    part = per_fault[per_fault["budget"] == budget]
    events = part.drop_duplicates("event")[["event", "type"]]
    rows = []
    for key, label in NAMES.items():
        mine = part[part["approach"] == key].set_index("event")
        if mine.empty:
            continue
        row = {"Approach": label}
        for event, kind in events.itertuples(index=False):
            r = mine.loc[event]
            row[f"{event} {kind.replace('_', ' ')}"] = "missed" if r["outcome"] == "missed" \
                else f"{r['outcome']}, {r['lead_days']:.1f} d"
        rows.append(row)
    return markdown(pd.DataFrame(rows))


def type_counts(per_fault, budget):
    part = per_fault[(per_fault["budget"] == budget) & per_fault["approach"].isin(["rf|all", "xgb|all", "lstm|all"])]
    rows = []
    for kind, group in part.groupby("type", sort=False):
        row = {"Fault type": kind.replace("_", " "), "Faults": group["event"].nunique()}
        for key in ["rf|all", "xgb|all", "lstm|all"]:
            mine = group[group["approach"] == key]
            row[NAMES[key]] = (f"detected {(mine['outcome'] != 'missed').sum()} of {len(mine)}, "
                               f"early {(mine['outcome'] == 'early').sum()} of {len(mine)}")
        rows.append(row)
    return markdown(pd.DataFrame(rows))


def validation_table(frozen):
    rows = []
    for key, label in NAMES.items():
        if key not in frozen["approaches"]:
            continue
        entry = frozen["approaches"][key]
        row = {"Approach": label, "AP": number(entry["average_precision"], 3)}
        for budget in ["0.5", "1.0"]:
            e = entry["budgets"][budget]["validation_events"]
            row[f"Early / detected at {budget}"] = f"{e['early']} / {e['detected']} of {e['faults']}"
            row[f"False alerts / month at {budget}"] = number(e["false_alerts_per_month"])
            row[f"Time in alert at {budget}"] = percent(e["share_of_time_in_alert"])
        rows.append(row)
    return markdown(pd.DataFrame(rows))


def ablation_table(frozen, results):
    sets = {"Test": results}
    if (METRICS / "stress_results.csv").exists():
        sets["Seed 100"] = pd.read_csv(METRICS / "stress_results.csv")
    names = {"all": "all", "no_ratio": "without capacity ratios", "no_load": "without load-derived"}
    rows = []
    for kind, label in [("rf", "Random Forest"), ("xgb", "XGBoost"), ("lstm", "LSTM")]:
        for variant, text in names.items():
            key = f"{kind}|{variant}"
            row = {"Model": label, "Features": text, "Inputs": len(frozen["approaches"][key]["features"]),
                   "Validation AP": number(frozen["approaches"][key]["average_precision"], 3)}
            for name, table in sets.items():
                for budget in [0.5, 1.0]:
                    r = table[(table["approach"] == key) & (table["budget"] == budget)].iloc[0]
                    if budget == 0.5:
                        row[f"{name} AP"] = number(r["average_precision"], 3)
                    row[f"{name} at {budget}: early, FA/month"] = \
                        f"{count(r['early'])}, {number(r['false_alerts_per_month'])}"
            rows.append(row)
    return markdown(pd.DataFrame(rows))


def diagnosis():
    separation = pd.read_csv(METRICS / "signal_separation.csv")
    separation = pd.DataFrame({"Feature": separation["signal"], "Training": separation["train"].map(number),
                               "Validation": separation["val"].map(number), "Test": separation["test"].map(number)})
    scores = pd.read_csv(METRICS / "score_by_split.csv")
    scores = pd.DataFrame({"Model": scores["model"],
                           "Validation: no fault / fault soon": [f"{a:.2f} / {b:.2f}" for a, b in
                                                                 zip(scores["val_no_fault"], scores["val_fault_soon"])],
                           "Test: no fault / fault soon": [f"{a:.2f} / {b:.2f}" for a, b in
                                                           zip(scores["test_no_fault"], scores["test_fault_soon"])]})
    context = pd.read_csv(METRICS / "test_alert_context.csv", keep_default_na=False)
    base = pd.read_csv(METRICS / "test_alert_context_base_rate.csv").iloc[0]
    false = context[(context["budget"] == 0.5) & (context["outcome"] == "false")]
    alerts = markdown(pd.DataFrame({"Model": false["model"], "Notification": false["notification"],
                                    "Disturbances in the previous 72 h":
                                        false["disturbances_previous_72h"].replace("", "none")}))
    return f"""## Why test is much worse than validation

**Single features separate less on test.** ROC AUC of one feature against the 14-day label, direction fixed on
training (0.5 is chance, below 0.5 means the direction reversed):

{markdown(separation)}

**So do the model scores** (mean score by true label):

{markdown(scores)}

Contributing reasons, none of them proven with 3 faults per period:

- Validation is the hot season (mean outdoor temperature about 31 °C) and test is milder (about 26 °C).
- Validation was used for early stopping, settings and thresholds, so its numbers were optimistic by construction.
- With 3 faults per period, one weak episode moves every metric. Efficiency and vibration, strong on validation, are
  close to chance on test as single features.

## What else was happening at the false alerts (budget 0.5)

{alerts}

{int(false['fault_like_disturbance'].sum())} of {len(false)} false alerts followed a simulated disturbance built to
look like early degradation (false precursor, efficiency dip or capacity dip). **This is weak evidence:** such a
disturbance was also present before {percent(base['fault_like'])} of all healthy scored test timestamps, and the three
models often fire at the same moments, so there are only a few independent cases. It is consistent with the
disturbances causing false alerts but does not show it. The disturbance log was read only for this description.
"""


def stress_section():
    path = METRICS / "stress_results.csv"
    if not path.exists():
        return ""
    results, per_fault = pd.read_csv(path), pd.read_csv(METRICS / "stress_per_fault.csv")
    test = pd.read_csv(METRICS / "test_results.csv")
    rows = []
    for key, label in NAMES.items():
        row = {"Approach": label}
        for budget in [0.5, 1.0]:
            a = test[(test["approach"] == key) & (test["budget"] == budget)].iloc[0]
            b = results[(results["approach"] == key) & (results["budget"] == budget)].iloc[0]
            if budget == 0.5:
                row["AP test → seed 100"] = f"{number(a['average_precision'])} → {number(b['average_precision'])}"
            row[f"Early at {budget}"] = f"{count(a['early'])} → {count(b['early'])}"
            row[f"False alerts / month at {budget}"] = \
                f"{number(a['false_alerts_per_month'])} → {number(b['false_alerts_per_month'])}"
        rows.append(row)
    share = results["positive_share"].dropna().iloc[0]
    notes = (ROOT / "docs" / "robustness_notes.md").read_text(encoding="utf-8").strip()
    return f"""## Robustness check: seed-100 data

90 days generated from a configuration frozen before any model was trained, scored with the same preprocessing,
features, models, thresholds and alert rules, with no refitting. Positive share {share:.3f}; 3 faults.
Fixed-schedule values are expected values.

{markdown(pd.DataFrame(rows))}

### All metrics, thresholds for 0.5 false alerts per month

{row_table(results, 0.5)}

{event_table(results, 0.5)}

{fault_table(per_fault, 0.5)}

### All metrics, thresholds for 1.0 false alerts per month

{row_table(results, 1.0)}

{event_table(results, 1.0)}

{fault_table(per_fault, 1.0)}

{notes}
"""


def main():
    frozen = json.loads((MODELS / "frozen.json").read_text())
    results = pd.read_csv(METRICS / "test_results.csv")
    per_fault = pd.read_csv(METRICS / "test_per_fault.csv")
    share = results["positive_share"].dropna().iloc[0]
    budgets = "".join(f"""
### Thresholds chosen for {budget} false alerts per month on validation

Timestamp level:

{row_table(results, budget)}

Fault-event level:

{event_table(results, budget)}

Per fault:

{fault_table(per_fault, budget)}
""" for budget in [0.5, 1.0])

    text = f"""# Model comparison

Generated by `python src/model_comparison.py`; do not edit by hand. All data is synthetic: nothing here shows how
these methods would behave on a real chiller.

## Findings

1. **No model is good enough to deploy.** Test average precision is 0.53 to 0.64 where a constant score gets
   {share:.2f}. On validation the same models reached about 0.82.
2. **The validation choice did not hold.** XGBoost had the highest validation average precision (by 0.005 to 0.009,
   which is noise). On test it has the lowest, and warned none of the 3 faults 7 days early at budget 0.5.
3. **No model beats the vibration rule on early warnings** at budget 0.5: the rule warned 2 of 3 faults early, the
   LSTM 1 and the two tree models 0. The rule also raised more false alerts (1.12 per month).
4. **All three models exceed the 0.5 false alert budget on test** (0.56 to 1.12 per month). The budget was met on
   validation only.
5. **The budget of 1 per month is not usable for the trees:** an alert is open 80 to 93% of the time, so their early
   warnings at that setting say little. A schedule that ignores the sensors gets 1.5 of 3 early at that budget.
6. **Scores are not calibrated probabilities** (see Calibration). `failure_probability_percent` is a risk score.
7. **On a new seed-100 set the ranking changed again** (Random Forest 2 of 3 early, XGBoost and LSTM 1; see the
   robustness check). No model is consistently best.
8. **One-signal rules match the models on average precision outside validation.** On test the output/load and supply
   temperature rules (0.61) beat both tree models, and only the LSTM (0.64) is higher. On seed 100 the four rules score
   0.73 to 0.76, level with the three models (0.73 to 0.75).

With 3 test faults, one fault is 33 percentage points. No difference in event counts here is statistically meaningful.

## How to read this

- Test period 2027-03-14 to 2027-06-30, 3 fault onsets (E12 mechanical, E13 cooling, E14 heat transfer), scored once
  after the models, thresholds and alert rules were frozen (tag `g3-freeze`).
- **Some validation and test readings had been inspected** while the cleaning rules were refined at Gate G2, so the
  test period is not completely untouched.
- AP = average precision (area under the precision-recall curve). Precision, recall, F1 and the false positive rate
  are per timestamp at the chosen threshold; the event tables count notifications and faults. "True" includes
  duplicates, meaning further alerts for a fault already warned.
- "Always alert" shows no alerts at budget 0.5 because re-notifying every 14 days already exceeds that budget, so
  the threshold selection fell back to never alerting.
- An early warning is a true alert at least 7 days before onset. Alerts opening during a fault are not counted.

## Validation (used to choose settings and thresholds)

{validation_table(frozen)}

## Test
{budgets}
## Results by fault type (budget 0.5)

{type_counts(per_fault, 0.5)}

One fault of each type: these counts describe three episodes, not a model's ability on a fault type.

## Ablation: does the result depend on the capacity ratios?

In the simulator `COP x power / load` recovers available capacity, so the models were also trained without those
ratios, and without anything derived from load.

{ablation_table(frozen, results)}

Removing the features does not consistently hurt: the largest loss is the LSTM without load-derived inputs on
validation (0.82 to 0.75), which mostly disappears on test (0.64 to 0.62). The differences are within what 3 faults can
produce, so the results do not visibly rest on that simulator artefact. The LSTM uses its own smaller input list. Vibration and supply air temperature still carry some load
information in `no_load`. The variant that looks best on test is not selected: that would be selecting on test.

## Calibration

Brier score on test (lower is better), against {share * (1 - share):.2f} for always predicting the positive share:
Random Forest {json.loads((METRICS / 'test_calibration.json').read_text())['rf']['brier']:.2f}, XGBoost
{json.loads((METRICS / 'test_calibration.json').read_text())['xgb']['brier']:.2f}, LSTM
{json.loads((METRICS / 'test_calibration.json').read_text())['lstm']['brier']:.2f}. All three are worse than the constant,
so the scores must not be read as failure probabilities. See figure `26_calibration.png`.

{diagnosis()}
## Which model to carry forward

Recorded before the seed-100 data was generated:

- **The validation choice remains XGBoost.** It was named before test was scored and is not rewritten.
- **For further work, the LSTM is the candidate:** best test average precision (0.64), fewest false alerts among the
  models (0.56 per month), and the only all-feature model with an early warning at budget 0.5. This preference uses
  test results, so the seed-100 data is its first independent check. It is also the hardest of the three to explain.
- **The vibration rule is the benchmark any model has to beat,** and today none does on early warnings.
- **Nothing should be deployed** on this evidence.

{stress_section()}
## Figures

In `outputs/figures/`: `16` comparison, `17` precision-recall, `18` confusion matrices, `19` risk and alert timeline,
`20` lead times, `21` ablation, `22` Random Forest importance, `23` and `24` XGBoost SHAP, `25` LSTM loss, `26`
calibration, and `27` to `29` for seed 100. Importance and SHAP values show what a model used, not what causes faults.
"""
    (ROOT / "docs" / "model_comparison.md").write_text(text, encoding="utf-8", newline="\n")
    print("wrote docs/model_comparison.md", len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
