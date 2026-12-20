"""Causal cleaning of the raw chiller readings.

Every step uses only the current and earlier rows. Learned values (spike scale, medians) are
fitted on the training period only. The corruption log is never read here.

    python src/preprocessing.py     # data/raw -> data/processed
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from generate_data import data_paths, load_config

ROOT = Path(__file__).resolve().parents[1]
SENSORS = [
    "Outdoor_Temp_C", "Indoor_Temp_C", "Humidity_%", "Chiller_Load_%", "Supply_Air_Temp_C",
    "Return_Air_Temp_C", "Power_kW", "COP", "Vibration_mm_s",
]
TRAIN_END = "2026-11-25"          # exclusive

# Plausibility limits (assumptions, deliberately wide): anything outside is a sensor error.
LIMITS = {
    "Outdoor_Temp_C": (-10, 55), "Indoor_Temp_C": (10, 40), "Humidity_%": (0, 100),
    "Chiller_Load_%": (0, 100), "Supply_Air_Temp_C": (0, 35), "Return_Air_Temp_C": (5, 40),
    "Power_kW": (1, 1500), "COP": (0.5, 12), "Vibration_mm_s": (0, 20),
}
# Two tiers: a suspicious reading gets an indicator; only strong evidence removes it.
FROZEN_FLAG_RUN = 8               # identical readings (2 h) before a sensor is flagged
FALSE_RUNS_ALLOWED = 0.1          # expected natural runs long enough to be removed, per sensor
SATURATION = {"Chiller_Load_%": 100, "Humidity_%": 100}   # a flat line here is real
SPIKE_WINDOW = 8                  # previous 2 h
SPIKE_THRESHOLD = 8               # robust standard deviations: flag
SPIKE_REMOVE_MARGIN = 2.0         # times the 99.9th percentile of training jumps: remove
FLAG_ONLY = ["Vibration_mm_s"]    # short vibration bursts can be real, so they are never removed
FFILL_LIMIT = 4                   # carry a value forward for at most 1 h


def load_raw(path=None):
    path = path or data_paths(load_config()["data_version"])[0]
    raw = pd.read_csv(path, parse_dates=["Timestamp"])
    raw[SENSORS + ["Fault"]] = raw[SENSORS + ["Fault"]].apply(pd.to_numeric, errors="coerce")
    return raw


def align_to_grid(raw):
    """Drop repeated timestamps (the first reading received wins) and expose gaps as empty rows."""
    ordered = raw.sort_values("Timestamp", kind="stable").drop_duplicates("Timestamp", keep="first")
    ordered = ordered.set_index("Timestamp")
    grid = pd.date_range(ordered.index[0], ordered.index[-1], freq="15min", name="Timestamp")
    aligned = ordered.reindex(grid)
    is_gap = pd.Series(~grid.isin(ordered.index), index=grid, name="is_gap")
    return aligned, is_gap        # Fault stays unknown inside gaps


def invalid_mask(data):
    mask = pd.DataFrame(False, index=data.index, columns=SENSORS)
    for sensor, (low, high) in LIMITS.items():
        mask[sensor] = (data[sensor] < low) | (data[sensor] > high)
    return mask


def run_length(value):
    """How many identical readings in a row end at this one (causal)."""
    run = value.ne(value.shift()).cumsum()
    return (value.groupby(run).cumcount() + 1).where(value.notna(), 0)


def frozen_masks(data, remove_run):
    """(flagged, removable). Earlier readings of a run cannot be known to be frozen yet."""
    flagged = pd.DataFrame(False, index=data.index, columns=SENSORS)
    removable = flagged.copy()
    for sensor in SENSORS:
        length = run_length(data[sensor])
        saturated = data[sensor] == SATURATION.get(sensor, np.nan)
        flagged[sensor] = (length >= FROZEN_FLAG_RUN) & ~saturated
        removable[sensor] = (length >= remove_run[sensor]) & ~saturated
    return flagged, removable


def spike_residual(data):
    """Distance of each reading from the median of the previous two hours."""
    previous_median = data[SENSORS].shift(1).rolling(SPIKE_WINDOW, min_periods=4).median()
    return data[SENSORS] - previous_median


def fit_params(data, train_end=TRAIN_END):
    """Learn run lengths, spike thresholds and historical medians from training rows only."""
    train = data[data.index < train_end]

    # A sensor that often repeats naturally needs a longer run before it is called frozen:
    # choose N so that (repeat probability)^(N-1) x rows stays below FALSE_RUNS_ALLOWED.
    remove_run = {}
    for sensor in SENSORS:
        value = train[sensor]
        both = value.notna() & value.shift().notna()
        repeat = float(np.clip((value == value.shift())[both].mean(), 1e-6, 0.99))
        needed = int(np.ceil(np.log(FALSE_RUNS_ALLOWED / len(train)) / np.log(repeat))) + 1
        remove_run[sensor] = max(FROZEN_FLAG_RUN, needed)

    residual = spike_residual(data).loc[train.index]
    scale = (residual - residual.median()).abs().median() * 1.4826
    flag_at = SPIKE_THRESHOLD * scale
    remove_at = np.maximum(flag_at, SPIKE_REMOVE_MARGIN * residual.abs().quantile(0.999))
    medians = train[SENSORS].groupby([train.index.month, train.index.hour]).median()
    hourly = train[SENSORS].groupby(train.index.hour).median()
    return {"frozen_remove_run": remove_run, "spike_flag_at": flag_at.to_dict(),
            "spike_remove_at": remove_at.to_dict(), "month_hour_median": medians, "hour_median": hourly}


def clean(raw, params=None):
    """Return the cleaned series, a table of what was flagged, and the fitted parameters."""
    data, is_gap = align_to_grid(raw)

    invalid = invalid_mask(data)
    data[SENSORS] = data[SENSORS].mask(invalid)
    params = params or fit_params(data)

    frozen, frozen_out = frozen_masks(data, params["frozen_remove_run"])
    data[SENSORS] = data[SENSORS].mask(frozen_out)

    jump = spike_residual(data).abs()
    spike = jump > pd.Series(params["spike_flag_at"])
    spike_out = jump > pd.Series(params["spike_remove_at"])
    spike_out[FLAG_ONLY] = False
    data[SENSORS] = data[SENSORS].mask(spike_out)

    # Imputation: short carry-forward, then the training median for that month and hour.
    # Rows lost in a timestamp gap are left empty rather than invented.
    missing = data[SENSORS].isna() & ~is_gap.to_numpy()[:, None]
    filled = data[SENSORS].ffill(limit=FFILL_LIMIT)
    keys = pd.MultiIndex.from_arrays([data.index.month, data.index.hour])
    month_hour = params["month_hour_median"].reindex(keys).set_axis(data.index)
    by_hour = params["hour_median"].reindex(data.index.hour).set_axis(data.index)
    filled = filled.fillna(month_hour).fillna(by_hour)
    data[SENSORS] = filled.mask(is_gap.to_numpy()[:, None] & np.ones((1, len(SENSORS)), dtype=bool))

    data["Fault"] = data["Fault"].astype("Int64")
    data["is_gap"] = is_gap
    # Indicators a model may use: they depend only on current and earlier readings.
    data["n_suspect_spike"] = spike.sum(axis=1)
    data["n_suspect_frozen"] = frozen.sum(axis=1)
    data["n_imputed"] = missing.sum(axis=1)

    flags = []
    for name, mask, removed in [("invalid", invalid, invalid), ("frozen", frozen | frozen_out, frozen_out),
                                ("spike", spike | spike_out, spike_out), ("imputed", missing, missing)]:
        hits = mask.stack()
        cells = hits[hits].index
        action = np.where(removed.stack().loc[cells], "filled" if name == "imputed" else "removed", "kept")
        flags.append(pd.DataFrame(cells.tolist(), columns=["Timestamp", "column"]).assign(flag=name, action=action))
    return data, pd.concat(flags, ignore_index=True), params


def main():
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    data, flags, params = clean(load_raw())
    data.to_csv(out / "hvac_clean.csv", date_format="%Y-%m-%d %H:%M", lineterminator="\n")
    flags.to_csv(out / "quality_flags.csv", index=False, date_format="%Y-%m-%d %H:%M", lineterminator="\n")
    saved = {"fitted_on": f"rows before {TRAIN_END}", "ffill_limit": FFILL_LIMIT,
             **{k: params[k] for k in ["frozen_remove_run", "spike_flag_at", "spike_remove_at"]}}
    (out / "cleaning_params.json").write_text(json.dumps(saved, indent=2))
    print(f"rows {len(data)}, gap rows {int(data['is_gap'].sum())}")
    print(flags.groupby(["flag", "action"]).size().to_string())
    print("frozen run needed to remove:", params["frozen_remove_run"])
    print("spike removal thresholds:", {k: round(v, 2) for k, v in params["spike_remove_at"].items()})


if __name__ == "__main__":
    main()
