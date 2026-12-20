"""Before/after comparison of two data versions, both cleaned with the current pipeline.

Signal measures use training rows only. Writes outputs/metrics/version_comparison.json.
Two variants that are never saved as data separate the effect of set-point changes from that of the dips.

    python src/version_compare.py
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dataset_checks import (ROOT, cleaning_score, cooling_separability, label_summary, no_skill_baseline,
                            scenario_diversity, single_signal_auc, threshold_baselines, training_frame)
from generate_data import generate, load_config
from preprocessing import clean

CONFIGS = {"v1": "generation_config_v1.json", "v2": "generation_config.json"}


def measure(config):
    tables = generate(config)
    data, flags, _ = clean(tables["raw"])
    events = tables["fault_events"]
    train, fault, onsets, label, scored = training_frame(data, events)
    auc = single_signal_auc(train, events, label, scored)
    return {
        "labels": label_summary(data, events, config),
        "diversity": scenario_diversity(events, tables["disturbances"],
                                        tables["row_scenarios"].set_index("Timestamp"), config),
        "auc": {name: auc[name] for name in ["Vibration_mm_s (24h mean)", "COP (24h mean)",
                                             "Output_per_load (24h mean)", "Supply_Air_Temp_C (24h mean)"]},
        "rules": threshold_baselines(train, events, onsets, fault),
        "no_skill": no_skill_baseline(onsets, fault),
        "cooling": cooling_separability(train, events, label, scored),
        "cleaning": cleaning_score(data, tables["corruption_log"], flags),
    }


def configs():
    """Both saved versions, plus v1 with set-point changes added and v2 with them taken out."""
    out = {v: load_config(Path(ROOT) / "config" / name) for v, name in CONFIGS.items()}
    setpoint = out["v2"]["disturbances"]["setpoint_change"]
    out["v1_plus_setpoint"] = {**out["v1"], "disturbances": {**out["v1"]["disturbances"], "setpoint_change": setpoint}}
    out["v2_without_setpoint"] = {**out["v2"], "disturbances": {k: v for k, v in out["v2"]["disturbances"].items()
                                                              if k != "setpoint_change"}}
    return out


if __name__ == "__main__":
    variants = configs()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = dict(zip(variants, pool.map(measure, variants.values())))
    (ROOT / "outputs/metrics/version_comparison.json").write_text(json.dumps(results, indent=2, default=float))
    for version, r in results.items():
        print(f"\n=== {version}")
        print("labels", {k: (v["fault_percent"], v["positive_percent"], v["scored_rows"]) for k, v in r["labels"].items()})
        print("rows_by_phase", r["diversity"]["rows_by_phase"])
        print("dips", r["diversity"]["sustained_dips"])
        print("auc", r["auc"])
        print("no_skill", r["no_skill"])
        print("cooling", r["cooling"])
        print("cleaning", {k: v for k, v in r["cleaning"].items() if k != "imputation_of_missing_cells"})
        for rule, budgets in r["rules"].items():
            print(rule, {k: (v["early"], v["detected"], round(v["false_alerts_per_month"], 2), v["early_by_type"])
                         for k, v in budgets.items()})
