"""Post-hoc analysis of the frozen results: why validation and test differ, and what else was happening at each alert.

    python src/analyse_errors.py

Nothing here feeds back into features, models or thresholds. It reads the simulator's disturbance log, which the
models never see, only to describe results that already exist.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from generate_data import data_paths, load_config
from modeling import NAMES, ROOT, load
from preprocessing import load_raw

METRICS = ROOT / "outputs" / "metrics"
SIGNALS = ["output_per_load_change_7d", "output_per_load_mean_7d", "power_per_load_mean_7d", "cop_dev_mean_24h",
           "supply_dev_mean_24h", "vibration_mean_24h"]
# Disturbance kinds built to resemble early degradation (chosen for this description, after seeing the results).
FAULT_LIKE = ["false_precursor", "efficiency_dip", "capacity_dip"]
LOOKBACK = pd.Timedelta(hours=72)


def signal_separation(config):
    """ROC AUC of single features per split. The direction is fixed on training, so below 0.5 means it reversed."""
    data, targets, features, _ = load(load_raw(), config["splits"])
    rows = []
    for name in SIGNALS:
        values, direction = {}, 1
        for split in ["train", "val", "test"]:
            mask = (targets["split"] == split) & targets["scored"] & features[name].notna()
            auc = roc_auc_score(targets.loc[mask, "label"].astype(int), features.loc[mask, name])
            if split == "train":
                direction = 1 if auc >= 0.5 else -1
            values[split] = auc if direction == 1 else 1 - auc
        rows.append({"signal": name, **values})
    for split in ["val", "test"]:
        mask = (targets["split"] == split) & targets["scored"]
        print(split, "mean outdoor temperature", round(float(data.loc[mask, "Outdoor_Temp_C"].mean()), 1))
    return pd.DataFrame(rows)


def score_by_split():
    validation = pd.read_csv(ROOT / "outputs" / "predictions" / "validation_scores.csv")
    test = pd.read_csv(ROOT / "outputs" / "predictions" / "test_predictions.csv")
    rows = []
    for kind, name in NAMES.items():
        part = test[(test["model"] == name) & (test["scored"] == 1) & test["score"].notna()]
        known = validation[validation["label"].notna() & validation[f"{kind}|all"].notna()]
        rows.append({"model": name,
                     "val_no_fault": known.loc[known["label"] == 0, f"{kind}|all"].mean(),
                     "val_fault_soon": known.loc[known["label"] == 1, f"{kind}|all"].mean(),
                     "test_no_fault": part.loc[part["label"] == 0, "score"].mean(),
                     "test_fault_soon": part.loc[part["label"] == 1, "score"].mean()})
    return pd.DataFrame(rows)


def alert_context(config, name):
    """Every notification of the three main models, with the simulated disturbances of the 72 h before it."""
    meta = data_paths(config["data_version"])[1]
    disturbances = pd.read_csv(meta / "disturbances.csv", parse_dates=["start", "end"])
    disturbances = disturbances[disturbances["kind"] != "vibration_spike"]     # minutes long
    table = pd.read_csv(ROOT / "outputs" / "predictions" / f"{name}_predictions.csv", parse_dates=["timestamp"])

    def kinds(moment):
        active = (disturbances["start"] <= moment) & (disturbances["end"] >= moment - LOOKBACK)
        return sorted(set(disturbances.loc[active, "kind"]))

    rows = []
    for budget in ["0.5", "1.0"]:
        for _, alert in table[table[f"new_alert_{budget}"] == 1].iterrows():
            if alert["fault"] == 1:
                outcome = "opened during a fault (not counted)"
            elif pd.isna(alert["label"]):
                outcome = "undetermined"
            else:
                outcome = "true" if alert["label"] == 1 else "false"
            found = kinds(alert["timestamp"])
            rows.append({"model": alert["model"], "budget": float(budget), "notification": alert["timestamp"],
                         "outcome": outcome, "disturbances_previous_72h": ", ".join(found),
                         "fault_like_disturbance": int(any(k in FAULT_LIKE for k in found))})
    healthy = table[(table["model"] == NAMES["rf"]) & (table["scored"] == 1) & (table["label"] == 0)]
    found = [kinds(t) for t in healthy["timestamp"]]
    base = {"any": float(np.mean([bool(f) for f in found])),
            "fault_like": float(np.mean([any(k in FAULT_LIKE for k in f) for f in found]))}
    return pd.DataFrame(rows), base


def main():
    config = load_config()
    separation = signal_separation(config)
    separation.to_csv(METRICS / "signal_separation.csv", index=False, lineterminator="\n")
    scores = score_by_split()
    scores.to_csv(METRICS / "score_by_split.csv", index=False, lineterminator="\n")
    context, base = alert_context(config, "test")
    context.to_csv(METRICS / "test_alert_context.csv", index=False, lineterminator="\n")
    pd.DataFrame([base]).to_csv(METRICS / "test_alert_context_base_rate.csv", index=False, lineterminator="\n")
    print(separation.round(3).to_string(index=False))
    print(scores.round(3).to_string(index=False))
    false = context[(context["outcome"] == "false") & (context["budget"] == 0.5)]
    print(f"false alerts at 0.5: {len(false)}, after a disturbance {(false['disturbances_previous_72h'] != '').sum()}, "
          f"after a fault-like one {false['fault_like_disturbance'].sum()}; base rates on healthy rows {base}")


if __name__ == "__main__":
    main()
