"""Causal cleaning of the raw chiller readings.

Every step uses only the current and earlier rows. Learned values (spike scale, medians) are
fitted on the training period only. The corruption log is never read here.

    python src/preprocessing.py     # data/raw -> data/processed
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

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
FROZEN_RUN = 8                    # identical readings (2 h) before a sensor is called frozen
SPIKE_WINDOW = 8                  # previous 2 h
SPIKE_THRESHOLD = 8               # robust standard deviations
FLAG_ONLY = ["Vibration_mm_s"]    # short vibration bursts can be real, so they are kept
FFILL_LIMIT = 4                   # carry a value forward for at most 1 h


def load_raw(path=ROOT / "data" / "raw" / "hvac_raw.csv"):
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


def frozen_mask(data):
    """True from the FROZEN_RUN-th identical reading onwards (earlier ones cannot be known yet)."""
    mask = pd.DataFrame(False, index=data.index, columns=SENSORS)
    for sensor in SENSORS:
        value = data[sensor]
        run = value.ne(value.shift()).cumsum()
        mask[sensor] = (value.groupby(run).cumcount() + 1 >= FROZEN_RUN) & value.notna()
    return mask


def spike_residual(data):
    """Distance of each reading from the median of the previous two hours."""
    previous_median = data[SENSORS].shift(1).rolling(SPIKE_WINDOW, min_periods=4).median()
    return data[SENSORS] - previous_median


def fit_params(data, train_end=TRAIN_END):
    """Learn the spike scale and the historical medians from training rows only."""
    train = data[data.index < train_end]
    residual = spike_residual(data).loc[train.index]
    scale = (residual - residual.median()).abs().median() * 1.4826
    medians = train[SENSORS].groupby([train.index.month, train.index.hour]).median()
    hourly = train[SENSORS].groupby(train.index.hour).median()
    return {"spike_scale": scale.to_dict(), "month_hour_median": medians, "hour_median": hourly}


def clean(raw, params=None):
    """Return the cleaned series, a table of what was flagged, and the fitted parameters."""
    data, is_gap = align_to_grid(raw)

    invalid = invalid_mask(data)
    data[SENSORS] = data[SENSORS].mask(invalid)
    frozen = frozen_mask(data)
    data[SENSORS] = data[SENSORS].mask(frozen)

    params = params or fit_params(data)
    threshold = SPIKE_THRESHOLD * pd.Series(params["spike_scale"])
    spike = spike_residual(data).abs() > threshold
    replace = spike.copy()
    replace[FLAG_ONLY] = False
    data[SENSORS] = data[SENSORS].mask(replace)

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

    flags = []
    for name, mask in [("invalid", invalid), ("frozen", frozen), ("spike", spike), ("imputed", missing)]:
        hits = mask.stack()
        flags.append(pd.DataFrame(hits[hits].index.tolist(), columns=["Timestamp", "column"]).assign(flag=name))
    return data, pd.concat(flags, ignore_index=True), params


def main():
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    data, flags, params = clean(load_raw())
    data.to_csv(out / "hvac_clean.csv", date_format="%Y-%m-%d %H:%M", lineterminator="\n")
    flags.to_csv(out / "quality_flags.csv", index=False, date_format="%Y-%m-%d %H:%M", lineterminator="\n")
    saved = {"fitted_on": f"rows before {TRAIN_END}", "spike_scale": params["spike_scale"],
             "frozen_run": FROZEN_RUN, "spike_threshold": SPIKE_THRESHOLD, "ffill_limit": FFILL_LIMIT}
    (out / "cleaning_params.json").write_text(json.dumps(saved, indent=2))
    print(f"rows {len(data)}, gap rows {int(data['is_gap'].sum())}")
    print(flags["flag"].value_counts().to_string())


if __name__ == "__main__":
    main()
