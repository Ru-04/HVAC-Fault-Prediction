"""Gate G2 diagnostics: is the dataset realistic, hard enough and properly cleaned?

Signal analysis uses TRAINING rows only. Cleaning quality, row counts, label counts and scenario
counts are aggregates over all periods. Writes outputs/metrics/dataset_checks_<version>.json.

    python src/dataset_checks.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluation import (HORIZON, STEPS_PER_DAY, future_onset_label, notifications, onset_positions,
                        score_notifications)
from generate_data import data_paths, generate, load_config
from preprocessing import SENSORS, TRAIN_END, load_raw

ROOT = Path(__file__).resolve().parents[1]
RULES = {  # name: (signal, +1 alarms when high / -1 when low)
    "vibration 24h mean, high": ("Vibration_mm_s (24h mean)", 1),
    "COP 24h mean, low": ("COP (24h mean)", -1),
    "output per load 24h mean, low": ("Output_per_load (24h mean)", -1),
    "supply air 24h mean, high": ("Supply_Air_Temp_C (24h mean)", 1),
}


def read(name, **kwargs):
    return pd.read_csv(ROOT / "data" / name, **kwargs)


def read_metadata(name, **kwargs):
    version = load_config()["data_version"]
    return pd.read_csv(data_paths(version)[1] / f"{name}.csv", **kwargs)


def load_all():
    clean = read("processed/hvac_clean.csv", parse_dates=["Timestamp"], index_col="Timestamp")
    events = read_metadata("fault_events", parse_dates=["degradation_start", "onset", "fault_end", "recovery_end"])
    scenarios = read_metadata("row_scenarios", parse_dates=["Timestamp"], index_col="Timestamp")
    return clean, events, scenarios


def schedule_fault(index, events):
    """Fault column rebuilt from the schedule, so that gap rows do not split an episode."""
    fault = np.zeros(len(index), dtype=int)
    for e in events.itertuples():
        fault[(index >= e.onset) & (index < e.fault_end)] = 1
    return fault


def split_name(index, config):
    names = pd.Series("", index=index)
    for name, (start, end) in config["splits"].items():
        names[(index >= start) & (index < end)] = name
    return names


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


def type_labels(index, events):
    """For each fault type, the rows within 14 days before an onset of that type."""
    labels = {}
    for kind in events["type"].unique():
        onsets = [index.get_loc(t) for t in events.loc[events["type"] == kind, "onset"] if t <= index[-1]]
        labels[kind] = future_onset_label(len(index), onsets)
    return labels


def auc(value, target, rows):
    score = roc_auc_score(target[rows], value[rows])
    return round(float(max(score, 1 - score)), 3)


def single_signal_auc(train, events, label, scored):
    """How well one signal alone ranks 'fault within 14 days' rows above other rows. 0.5 is chance."""
    signals = diagnostic_signals(train)
    by_type = type_labels(train.index, events)
    table = {}
    for name in signals:
        value = signals[name].to_numpy(dtype=float)
        usable = scored & ~np.isnan(value)
        entry = {"all_faults": auc(value, label, usable)}
        for kind, positive in by_type.items():
            entry[kind] = auc(value, positive, usable & ((label == 0) | (positive == 1)))
        table[name] = entry
    return table


def threshold_baselines(train, events, onsets, fault, budgets=(0.5, 1.0)):
    """Best early detection one fixed threshold can reach within each false alert budget (in-sample)."""
    signals = diagnostic_signals(train)
    types = [events.loc[events["onset"] == train.index[o], "type"].iloc[0] for o in onsets]
    totals = pd.Series(types).value_counts().to_dict()
    out = {}
    for rule, (signal, direction) in RULES.items():
        value = direction * signals[signal].to_numpy(dtype=float)
        filled = np.nan_to_num(value, nan=-np.inf)
        results = [score_notifications(notifications(filled > np.nanquantile(value, q)), onsets, fault)
                   for q in np.linspace(0.50, 0.999, 120)]
        out[rule] = {}
        for budget in budgets:
            allowed = [r for r in results if r["false_alerts_per_month"] <= budget]
            best = max(allowed, key=lambda r: (r["early"], r["detected"]))
            early_by_type = {t: f"{sum(1 for k, lead in zip(types, best['leads']) if k == t and lead is not None and lead >= 7)}"
                                f"/{n}" for t, n in totals.items()}
            out[rule][f"budget_{budget}"] = {**{k: v for k, v in best.items() if k != "leads"},
                                             "early_by_type": early_by_type}
    return out


def no_skill_baseline(onsets, fault, budgets=(0.5, 1.0)):
    """Chance level: notify every P days, ignoring all sensors, averaged over every start offset.
    P is the shortest whole number of days whose mean false alert rate fits the budget."""
    out, n = {}, len(fault)
    for budget in budgets:
        for days in range(14, 121):
            period = days * STEPS_PER_DAY
            runs = [score_notifications(list(range(offset, n, period)), onsets, fault)
                    for offset in range(0, period, STEPS_PER_DAY // 4)]
            false_rate = float(np.mean([r["false_alerts_per_month"] for r in runs]))
            if false_rate <= budget:
                out[f"budget_{budget}"] = {
                    "notify_every_days": days, "false_alerts_per_month": round(false_rate, 2),
                    "expected_detected": round(float(np.mean([r["detected"] for r in runs])), 1),
                    "expected_early": round(float(np.mean([r["early"] for r in runs])), 1)}
                break
    return out


def capacity_dependency(config, events):
    """Why output per load is so informative: it is the simulator's available capacity."""
    tables = generate(config)
    physics = tables["physics"].set_index("Timestamp")
    truth = tables["clean_truth"].set_index("Timestamp")          # sensor noise, no corruption
    train = physics.index < TRAIN_END
    physics, truth = physics[train], truth[train]
    exact = physics["cooling_kw"] / physics["Chiller_Load_%"] - physics["capacity_kw"] / 100
    identity = physics["COP"] * physics["Power_kW"] - physics["cooling_kw"]

    measured = truth["COP"] * truth["Power_kW"] / truth["Chiller_Load_%"]
    true_ratio = physics["capacity_kw"] / 100
    error = measured / true_ratio - 1
    daily = lambda s: s.rolling(STEPS_PER_DAY, min_periods=48).mean()

    fault = schedule_fault(physics.index, events)
    label = future_onset_label(len(physics), onset_positions(fault))
    usable = (fault == 0) & (physics.index < pd.Timestamp(TRAIN_END) - pd.Timedelta(days=14))

    # Counterfactual: if Load % meant "share of RATED capacity", the same ratio would be constant.
    rated = config["chiller"]["rated_capacity_kw"]
    noise = np.random.default_rng(0).normal(0, config["sensors"]["Chiller_Load_%"]["noise_sigma"], len(physics))
    alternative = truth["COP"] * truth["Power_kW"] / np.round(100 * physics["cooling_kw"] / rated + noise)
    return {
        "identity_cop_x_power_equals_cooling_max_error_kw": float(identity.abs().max()),
        "identity_cooling_per_load_equals_capacity_max_error": float(exact.abs().max()),
        "training_rows_saturated_at_full_load": int((physics["demand_kw"] > physics["capacity_kw"]).sum()),
        "measured_vs_true_relative_error_std_15min": round(float(error.std()), 4),
        "measured_vs_true_relative_error_std_24h": round(float(daily(error).std()), 4),
        "correlation_24h_measured_ratio_with_true_capacity": round(float(daily(measured).corr(daily(true_ratio))), 3),
        "auc_24h_current_load_definition": auc(daily(measured).to_numpy(), label, usable & daily(measured).notna().to_numpy()),
        "auc_24h_if_load_were_share_of_rated": auc(daily(alternative).to_numpy(), label, usable & daily(alternative).notna().to_numpy()),
    }


def cooling_separability(train, events, label, scored):
    """What the cooling-fault AUC means, and how far the supply temperature distributions overlap."""
    cooling = type_labels(train.index, events).get("cooling")
    negative = scored & (label == 0)
    positive = scored & (cooling == 1)
    cooling_onsets = events[(events["type"] == "cooling") & (events["onset"] <= train.index[-1])]
    out = {"positive_rows": int(positive.sum()), "negative_rows": int(negative.sum()),
           "independent_cooling_events": len(cooling_onsets)}
    for name, value in [("15min", train["Supply_Air_Temp_C"]),
                        ("24h mean", train["Supply_Air_Temp_C"].rolling(STEPS_PER_DAY, min_periods=48).mean())]:
        value = value.to_numpy(dtype=float)
        ok = ~np.isnan(value)
        low, high = value[negative & ok], value[positive & ok]
        bins = np.arange(min(low.min(), high.min()), max(low.max(), high.max()) + 0.2, 0.1)
        shared = np.minimum(np.histogram(low, bins, density=True)[0], np.histogram(high, bins, density=True)[0])
        ninety_ninth = np.quantile(low, 0.99)
        entry = {"auc": auc(value, cooling, ok & (negative | positive)),
                 "distribution_overlap": round(float(shared.sum() * 0.1), 3),
                 "normal_p99": round(float(ninety_ninth), 2),
                 "share_of_cooling_rows_above_normal_p99": round(float((high > ninety_ninth).mean()), 3)}
        for near, far in [(0, 5), (5, 10), (10, 14)]:
            rows = np.zeros(len(train), dtype=bool)
            for onset in cooling_onsets["onset"]:
                rows |= (train.index >= onset - pd.Timedelta(days=far)) & (train.index < onset - pd.Timedelta(days=near))
            entry[f"share_above_p99_{near}_to_{far}_days_before"] = round(float((value[rows & ok] > ninety_ninth).mean()), 3)
        out[name] = entry
    return out


def scenario_diversity(events, disturbances, scenarios, config):
    """Counts from simulator metadata: how much of each kind of behaviour every split holds."""
    disturbances = disturbances.copy()
    disturbances["split"] = split_name(pd.DatetimeIndex(disturbances["start"]), config).to_numpy()
    clear = lambda start, end, first: all(end < e[first] or start > e["recovery_end"] for _, e in events.iterrows())
    events = events.assign(window_start=np.minimum(events["degradation_start"], events["onset"] - pd.Timedelta(days=14)))
    dips = {}
    for kind in ["efficiency_dip", "capacity_dip"]:
        for split in config["splits"]:
            part = disturbances[(disturbances["kind"] == kind) & (disturbances["split"] == split)]
            dips[f"{kind} | {split}"] = {
                "total": len(part),
                "clear_of_fault_episodes": sum(clear(r.start, r.end, "degradation_start") for r in part.itertuples()),
                "also_outside_14_day_window": sum(clear(r.start, r.end, "window_start") for r in part.itertuples()),
            }
    split = split_name(scenarios.index, config)
    phase = scenarios["phase"].where(scenarios["phase"].isin(["healthy", "degradation", "fault", "recovery"]), "temporary")
    return {
        "disturbances_by_split": disturbances.groupby(["kind", "split"]).size().unstack(fill_value=0).to_dict("index"),
        "sustained_dips": dips,
        "rows_by_phase": pd.crosstab(split, phase).to_dict("index"),
    }


def reconciliation(raw, clean):
    duplicates = int(raw["Timestamp"].duplicated().sum())
    gaps = int(clean["is_gap"].sum())
    return {"raw_rows": len(raw), "duplicates_removed": duplicates, "unique_raw_timestamps": len(raw) - duplicates,
            "missing_timestamps_restored": gaps, "cleaned_rows": len(clean),
            "balances": len(raw) - duplicates + gaps == len(clean),
            "continuous_15min": bool(clean.index.to_series().diff().dropna().eq(pd.Timedelta("15min")).all())}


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


def cleaning_score(clean, log, flags):
    """Compare what the cleaner did with what was injected (the log is used only here)."""
    errors = flags[flags["flag"] != "imputed"]
    removed = set(zip(*[errors[errors["action"] == "removed"][c] for c in ["Timestamp", "column"]]))
    flagged = set(zip(errors["Timestamp"], errors["column"]))
    cells = log[log["column"] != "*"]
    cells = cells[~cells["Timestamp"].isin(clean.index[clean["is_gap"]])]

    out = {}
    for issue in ["invalid", "outlier", "frozen"]:
        keys = list(zip(*[cells.loc[cells["issue"] == issue, c] for c in ["Timestamp", "column"]]))
        out[issue] = {"injected": len(keys), "removed": sum(k in removed for k in keys),
                      "flagged_but_kept": sum(k in flagged and k not in removed for k in keys),
                      "not_noticed": sum(k not in flagged for k in keys)}
    injected = set(zip(cells["Timestamp"], cells["column"]))
    out["good_readings_removed"] = len(removed - injected)
    out["good_readings_flagged_but_kept"] = len(flagged - removed - injected)

    missing_error = {}
    missing = cells[cells["issue"] == "missing"]
    for sensor, part in missing.groupby("column"):
        difference = clean.loc[part["Timestamp"], sensor].to_numpy() - part["original_value"].to_numpy()
        missing_error[sensor] = {"cells": len(part), "mean_abs_error": round(float(np.nanmean(np.abs(difference))), 3),
                                 "sensor_std": round(float(clean[sensor].std()), 3)}
    out["imputation_of_missing_cells"] = missing_error
    return out


def quality_before_after(clean):
    raw = load_raw()
    summary = lambda d: {s: {"min": round(float(d[s].min()), 2), "max": round(float(d[s].max()), 2),
                             "std": round(float(d[s].std()), 2), "missing": int(d[s].isna().sum())} for s in SENSORS}
    return {
        "raw": {"rows": len(raw), "duplicate_timestamps": int(raw["Timestamp"].duplicated().sum()),
                "missing_cells": int(raw[SENSORS].isna().sum().sum()), "sensors": summary(raw)},
        "clean": {"rows": len(clean), "gap_rows": int(clean["is_gap"].sum()),
                  "missing_cells_outside_gaps": int(clean.loc[~clean["is_gap"], SENSORS].isna().sum().sum()),
                  "sensors": summary(clean)},
    }


def iqr_would_remove(train, scenarios):
    """Why a global IQR rule is not used: share of rows it would flag, healthy versus degrading."""
    phases = scenarios.loc[train.index, "phase"]
    q1, q3 = train[SENSORS].quantile(0.25), train[SENSORS].quantile(0.75)
    flagged = (train[SENSORS] < q1 - 1.5 * (q3 - q1)) | (train[SENSORS] > q3 + 1.5 * (q3 - q1))
    return {phase: {s: round(100 * float(flagged.loc[phases == phase, s].mean()), 2)
                    for s in ["Vibration_mm_s", "COP", "Supply_Air_Temp_C", "Power_kW"]}
            for phase in ["healthy", "degradation", "fault"]}


def main():
    config = load_config()
    clean, events, scenarios = load_all()
    disturbances = read_metadata("disturbances", parse_dates=["start", "end"])
    train, fault, onsets, label, scored = training_frame(clean, events)
    results = {
        "data_version": config["data_version"],
        "reconciliation": reconciliation(load_raw(), clean),
        "labels_by_split": label_summary(clean, events, config),
        "diversity": scenario_diversity(events, disturbances, scenarios, config),
        "quality": quality_before_after(clean),
        "cleaning": cleaning_score(clean, read_metadata("corruption_log", parse_dates=["Timestamp"]),
                                   read("processed/quality_flags.csv", parse_dates=["Timestamp"])),
        "iqr_flag_percent_train": iqr_would_remove(train, scenarios),
        "fault_progression_train": fault_progression(train, events),
        "single_signal_auc_train": single_signal_auc(train, events, label, scored),
        "threshold_rules_train": threshold_baselines(train, events, onsets, fault),
        "no_skill_train": no_skill_baseline(onsets, fault),
        "capacity_dependency_train": capacity_dependency(config, events),
        "cooling_separability_train": cooling_separability(train, events, label, scored),
    }
    out = ROOT / "outputs" / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"dataset_checks_{config['data_version']}.json").write_text(json.dumps(results, indent=2, default=float))
    for key in ["reconciliation", "labels_by_split", "diversity", "cleaning", "capacity_dependency_train",
                "cooling_separability_train", "threshold_rules_train", "no_skill_train"]:
        print(f"\n== {key}")
        print(json.dumps(results[key], default=float))


if __name__ == "__main__":
    main()
