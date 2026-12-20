"""Gate G2 diagnostics: is the dataset realistic, hard enough and properly cleaned?

Signal analysis uses TRAINING rows only. Cleaning quality and label counts are aggregates.
Writes outputs/metrics/dataset_checks.json.

    python src/dataset_checks.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluation import (HORIZON, STEPS_PER_DAY, future_onset_label, notifications, onset_positions,
                        score_notifications)
from generate_data import load_config
from preprocessing import SENSORS, TRAIN_END, load_raw

ROOT = Path(__file__).resolve().parents[1]


def read(name, **kwargs):
    return pd.read_csv(ROOT / "data" / name, **kwargs)


def load_all():
    clean = read("processed/hvac_clean.csv", parse_dates=["Timestamp"], index_col="Timestamp")
    events = read("metadata/fault_events.csv", parse_dates=["degradation_start", "onset", "fault_end", "recovery_end"])
    scenarios = read("metadata/row_scenarios.csv", parse_dates=["Timestamp"], index_col="Timestamp")
    return clean, events, scenarios


def schedule_fault(index, events):
    """Fault column rebuilt from the schedule, so that gap rows do not split an episode."""
    fault = np.zeros(len(index), dtype=int)
    for e in events.itertuples():
        fault[(index >= e.onset) & (index < e.fault_end)] = 1
    return fault


def label_summary(clean, events, config):
    fault = schedule_fault(clean.index, events)
    label = future_onset_label(len(clean), onset_positions(fault))
    rows = {}
    for name, (start, end) in config["splits"].items():
        inside = (clean.index >= start) & (clean.index < end)
        scored = inside & (clean.index < pd.Timestamp(end) - pd.Timedelta(days=14)) & (fault == 0) & ~clean["is_gap"]
        rows[name] = {
            "rows": int(inside.sum()), "fault_rows": int(fault[inside].sum()),
            "fault_percent": round(100 * fault[inside].mean(), 2), "scored_rows": int(scored.sum()),
            "positive_rows": int(label[scored].sum()), "positive_percent": round(100 * label[scored].mean(), 1),
            "fault_episodes": int(((events["onset"] >= start) & (events["onset"] < end)).sum()),
        }
    return rows


def training_frame(clean, events):
    train = clean[clean.index < TRAIN_END].copy()
    fault = schedule_fault(train.index, events)
    onsets = onset_positions(fault)
    label = future_onset_label(len(train), onsets)
    scored = (fault == 0) & ~train["is_gap"] & (train.index < pd.Timestamp(TRAIN_END) - pd.Timedelta(days=14))
    return train, fault, onsets, label, np.asarray(scored)


def diagnostic_signals(train):
    """Raw sensors, their 24 h means and two physical ratios. Diagnostics only, not model features."""
    base = train[SENSORS].copy()
    base["Output_per_load"] = base["COP"] * base["Power_kW"] / base["Chiller_Load_%"]
    base["Power_per_load"] = base["Power_kW"] / base["Chiller_Load_%"]
    daily = base.rolling(STEPS_PER_DAY, min_periods=48).mean().add_suffix(" (24h mean)")
    return pd.concat([base, daily], axis=1)


def single_signal_auc(train, events, label, scored):
    """How well one signal alone separates 'fault within 14 days' rows. 0.5 is chance."""
    signals = diagnostic_signals(train)
    type_masks = {}
    for kind in events["type"].unique():
        onsets = [train.index.get_loc(t) for t in events.loc[events["type"] == kind, "onset"] if t < train.index[-1]]
        type_masks[kind] = future_onset_label(len(train), onsets)

    table = {}
    for name in signals:
        value = signals[name].to_numpy(dtype=float)
        usable = scored & ~np.isnan(value)

        def auc(rows, target):
            score = roc_auc_score(target[rows], value[rows])
            return round(float(max(score, 1 - score)), 3)

        entry = {"all_faults": auc(usable, label)}
        for kind, positive in type_masks.items():
            rows = usable & ((label == 0) | (positive == 1))
            entry[kind] = auc(rows, positive)
        table[name] = entry
    return table


def best_threshold_rule(value, onsets, fault, budget):
    """Best early detection one threshold can reach within a false alert budget (in-sample)."""
    best = None
    for quantile in np.linspace(0.50, 0.999, 120):
        above = np.nan_to_num(value, nan=-np.inf) > np.nanquantile(value, quantile)
        result = score_notifications(notifications(above), onsets, fault)
        if result["false_alerts_per_month"] <= budget:
            if best is None or (result["early"], result["detected"]) > (best["early"], best["detected"]):
                best = result
    return best


def threshold_baselines(train, onsets, fault):
    signals = diagnostic_signals(train)
    rules = {
        "vibration 24h mean, high": signals["Vibration_mm_s (24h mean)"].to_numpy(),
        "COP 24h mean, low": -signals["COP (24h mean)"].to_numpy(),
        "output per load 24h mean, low": -signals["Output_per_load (24h mean)"].to_numpy(),
    }
    return {name: {f"budget_{b}": best_threshold_rule(value, onsets, fault, b) for b in (0.5, 1.0)}
            for name, value in rules.items()}


def fault_progression(train, events):
    """Mean readings per training fault: before degradation, just before onset, after repair."""
    columns = ["Vibration_mm_s", "COP", "Supply_Air_Temp_C", "Indoor_Temp_C", "Chiller_Load_%"]
    out = []
    for e in events[events["onset"] < TRAIN_END].itertuples():
        windows = {
            "before": (e.degradation_start - pd.Timedelta(days=7), e.degradation_start),
            "last_3_days": (e.onset - pd.Timedelta(days=3), e.onset),
            "after_repair": (e.recovery_end, e.recovery_end + pd.Timedelta(days=5)),
        }
        row = {"event": e.event_id, "type": e.type}
        for name, (a, b) in windows.items():
            part = train.loc[(train.index >= a) & (train.index < b), columns].mean()
            row.update({f"{c} {name}": round(float(part[c]), 2) for c in columns})
        out.append(row)
    return out


def cleaning_score(clean):
    """Compare what the cleaner flagged with what was injected (the log is used only here)."""
    log = read("metadata/corruption_log.csv", parse_dates=["Timestamp"])
    flags = read("processed/quality_flags.csv", parse_dates=["Timestamp"])
    kept_flag = (flags["flag"] == "spike") & (flags["column"] == "Vibration_mm_s")   # flagged, not replaced
    taken = flags[flags["flag"].isin(["invalid", "frozen", "spike"]) & ~kept_flag]
    removed = set(zip(taken["Timestamp"], taken["column"]))
    cells = log[log["column"] != "*"]
    cells = cells[~cells["Timestamp"].isin(clean.index[clean["is_gap"]])]

    detection = {}
    for issue in ["invalid", "outlier", "frozen"]:
        part = cells[cells["issue"] == issue]
        hit = [(t, c) in removed for t, c in zip(part["Timestamp"], part["column"])]
        detection[issue] = {"injected": len(part), "removed": int(sum(hit))}
    vib = cells[(cells["issue"] == "outlier") & (cells["column"] == "Vibration_mm_s")]
    kept = [(t, c) not in removed for t, c in zip(vib["Timestamp"], vib["column"])]
    detection["outlier"]["vibration_outliers_left_in_by_design"] = int(sum(kept))

    injected = set(zip(cells["Timestamp"], cells["column"]))
    disturbed = read("metadata/row_scenarios.csv", parse_dates=["Timestamp"], index_col="Timestamp")["phase"]
    spikes = flags[(flags["flag"] == "spike") & (flags["column"] != "Vibration_mm_s")]
    wrong = [(t, c) for t, c in zip(spikes["Timestamp"], spikes["column"]) if (t, c) not in injected]
    frozen = flags[flags["flag"] == "frozen"]
    detection["good_readings_removed_as_frozen"] = int(sum((t, c) not in injected
                                                          for t, c in zip(frozen["Timestamp"], frozen["column"])))
    detection["good_readings_removed_as_spikes"] = {
        "count": len(wrong),
        "during_disturbance_degradation_or_fault": int(sum(disturbed.loc[t] != "healthy" for t, _ in wrong)),
    }

    errors = {}
    missing = cells[cells["issue"] == "missing"]
    for sensor, part in missing.groupby("column"):
        difference = clean.loc[part["Timestamp"], sensor].to_numpy() - part["original_value"].to_numpy()
        errors[sensor] = {"cells": len(part), "mean_abs_error": round(float(np.nanmean(np.abs(difference))), 3),
                          "sensor_std": round(float(clean[sensor].std()), 3)}
    detection["imputation_of_missing_cells"] = errors
    return detection


def quality_before_after(clean):
    raw = load_raw()
    values = raw[SENSORS]
    summary = lambda d: {s: {"min": round(float(d[s].min()), 2), "max": round(float(d[s].max()), 2),
                             "mean": round(float(d[s].mean()), 2), "std": round(float(d[s].std()), 2),
                             "missing": int(d[s].isna().sum())} for s in SENSORS}
    return {
        "raw": {"rows": len(raw), "duplicate_timestamps": int(raw["Timestamp"].duplicated().sum()),
                "missing_cells": int(values.isna().sum().sum()), "sensors": summary(raw)},
        "clean": {"rows": len(clean), "duplicate_timestamps": int(clean.index.duplicated().sum()),
                  "gap_rows": int(clean["is_gap"].sum()),
                  "missing_cells_outside_gaps": int(clean.loc[~clean["is_gap"], SENSORS].isna().sum().sum()),
                  "sensors": summary(clean)},
    }


def iqr_would_remove(train, events):
    """Why a global IQR rule is not used: share of rows it would flag, healthy versus degrading."""
    scenarios = read("metadata/row_scenarios.csv", parse_dates=["Timestamp"], index_col="Timestamp").loc[train.index]
    q1, q3 = train[SENSORS].quantile(0.25), train[SENSORS].quantile(0.75)
    flagged = (train[SENSORS] < q1 - 1.5 * (q3 - q1)) | (train[SENSORS] > q3 + 1.5 * (q3 - q1))
    return {phase: {s: round(100 * float(flagged.loc[scenarios["phase"] == phase, s].mean()), 2)
                    for s in ["Vibration_mm_s", "COP", "Supply_Air_Temp_C", "Power_kW"]}
            for phase in ["healthy", "degradation", "fault"]}


def main():
    config = load_config()
    clean, events, _ = load_all()
    train, fault, onsets, label, scored = training_frame(clean, events)
    results = {
        "labels_by_split": label_summary(clean, events, config),
        "quality": quality_before_after(clean),
        "cleaning": cleaning_score(clean),
        "iqr_flag_percent_train": iqr_would_remove(train, events),
        "fault_progression_train": fault_progression(train, events),
        "single_signal_auc_train": single_signal_auc(train, events, label, scored),
        "threshold_rules_train": threshold_baselines(train, onsets, fault),
    }
    out = ROOT / "outputs" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_checks.json").write_text(json.dumps(results, indent=2, default=float))

    for key in ["labels_by_split", "cleaning", "iqr_flag_percent_train", "threshold_rules_train"]:
        print(f"\n== {key}")
        print(json.dumps(results[key], default=float))
    print("\n== fault progression (training faults)")
    print(pd.DataFrame(results["fault_progression_train"]).set_index("event").T.to_string())
    print("\n== single signal ROC AUC (training)")
    print(pd.DataFrame(results["single_signal_auc_train"]).T.sort_values("all_faults", ascending=False).to_string())
    print("\n== healthy/all ranges, clean data")
    print(pd.DataFrame(results["quality"]["clean"]["sensors"]).T.to_string())


if __name__ == "__main__":
    main()
