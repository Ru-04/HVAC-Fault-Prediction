"""Audit of readings the cleaner changed although nothing had been injected there.

The corruption log and simulator truth are used here for scoring only; the cleaner never sees them.
Data is regenerated in memory from a configuration, so any data version can be audited.

    python src/cleaning_audit.py --config config/generation_config_v1.json --label before
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import future_onset_label, onset_positions
from generate_data import generate, load_config
from preprocessing import FFILL_LIMIT, SENSORS, TRAIN_END, clean

ROOT = Path(__file__).resolve().parents[1]
KEPT_METHODS = ["spike_kept", "frozen_kept"]     # indicator only, value untouched


def removed_cells(flags):
    """(Timestamp, sensor, method) for every reading the cleaner actually took out."""
    taken = flags[flags["flag"].isin(["invalid", "frozen", "spike"])]
    if "action" in taken:
        taken = taken[taken["action"] != "kept"]
    else:       # first cleaner version: vibration spikes were flagged but never removed
        taken = taken[~((taken["flag"] == "spike") & (taken["column"] == "Vibration_mm_s"))]
    return taken


def audit(config, cleaner=clean):
    tables = generate(config)
    data, flags, _ = cleaner(tables["raw"])
    truth = tables["clean_truth"].set_index("Timestamp")
    log = tables["corruption_log"]
    injected = set(zip(log["Timestamp"], log["column"]))
    scenarios = tables["row_scenarios"].set_index("Timestamp")
    fault = truth["Fault"].to_numpy()
    pre_fault = pd.Series(future_onset_label(len(truth), onset_positions(fault)) * (fault == 0), index=truth.index)

    taken = removed_cells(flags)
    false = taken[[(t, c) not in injected for t, c in zip(taken["Timestamp"], taken["column"])]].copy()

    # How each removed reading was filled: carried forward (first hour) or training median.
    raw = tables["raw"].drop_duplicates("Timestamp").set_index("Timestamp").reindex(truth.index)
    hole = raw[SENSORS].isna()
    for t, c in zip(taken["Timestamp"], taken["column"]):
        hole.at[t, c] = True
    position = {c: hole[c].astype(int).groupby((~hole[c]).cumsum()).cumsum() for c in SENSORS}

    def disturbance_near(t, sensor):
        """Disturbances active at t, or ended within the previous 2 h (the filter's memory)."""
        d = tables["disturbances"]
        near = d[(d["start"] <= t) & (d["end"] + pd.Timedelta(hours=2) >= t)]
        near = near[(near["kind"] != "sensor_bias") | (near["sensor"] == sensor)]
        return "+".join(sorted(set(near["kind"])))

    rows = []
    for t, sensor, method in zip(false["Timestamp"], false["column"], false["flag"]):
        split = "train" if t < pd.Timestamp(TRAIN_END) else "validation" if t < pd.Timestamp("2027-03-14") else "test"
        true_value, final = truth.at[t, sensor], data.at[t, sensor]
        rows.append({
            "timestamp": t, "sensor": sensor, "method": method, "split": split,
            "scenario": scenarios.at[t, "scenario"], "phase": scenarios.at[t, "phase"],
            "disturbance": disturbance_near(t, sensor),
            "within_14d_before_fault": bool(pre_fault[t]),
            "action": "replaced by forward fill" if position[sensor][t] <= FFILL_LIMIT else "replaced by median",
            "true_value": true_value, "cleaned_value": final, "error": round(float(final - true_value), 3),
        })
    table = pd.DataFrame(rows)

    # Did cleaning change degradation behaviour? Compare 24 h means with the uncorrupted truth
    # on training rows in the 14 days before a fault.
    window = (truth.index < TRAIN_END) & (pre_fault == 1).to_numpy()
    effect = {}
    for sensor in SENSORS:
        difference = (data[sensor].rolling(96, min_periods=48).mean() - truth[sensor].rolling(96, min_periods=48).mean()).abs()
        effect[sensor] = {"max_24h_mean_difference": round(float(difference[window].max()), 3),
                          "as_share_of_sensor_std": round(float(difference[window].max() / truth[sensor].std()), 3)}
    return table, pd.DataFrame(effect).T


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "config" / "generation_config.json")
    parser.add_argument("--label", default="after")
    args = parser.parse_args()
    config = load_config(args.config)
    table, effect = audit(config)
    name = f"false_positives_{config.get('data_version', 'v1')}_{args.label}"
    out = ROOT / "outputs" / "metrics"
    table.to_csv(out / f"{name}.csv", index=False)
    effect.to_csv(out / f"{name}_effect.csv")
    print(f"{len(table)} good readings removed")
    if len(table):
        for keys in [["sensor", "method"], ["split", "phase"], ["method", "disturbance"], ["within_14d_before_fault"], ["action"]]:
            print("\n" + table.groupby(keys).size().to_string())
        print("\nworst absolute error by sensor\n" + table.assign(e=table["error"].abs()).groupby("sensor")["e"].max().to_string())
    print("\neffect on pre-fault 24 h means (training)\n" + effect.to_string())
