"""Causal features (milestone M4). The value at time t uses readings at t and earlier only.

Two things are learned, both from healthy training rows and then frozen: the expected reading for
given weather (and load), and the level that counts as abnormal. A healthy row is a training row with
no fault in the past 2 days, none in the next 14 days, and no filled value.

    python src/features.py      # writes data/processed/features.csv.gz and docs/feature_dictionary.md
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dataset import STEPS_PER_DAY, WARMUP, target_table, window_count
from generate_data import load_config
from preprocessing import SENSORS, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
DAY = STEPS_PER_DAY

SHORT = {"Outdoor_Temp_C": "outdoor_temp", "Indoor_Temp_C": "indoor_temp", "Humidity_%": "humidity",
         "Chiller_Load_%": "load", "Supply_Air_Temp_C": "supply_temp", "Return_Air_Temp_C": "return_temp",
         "Power_kW": "power", "COP": "cop", "Vibration_mm_s": "vibration"}

# name of the learned expectation -> (signal it explains, whether load is one of its inputs)
EXPECTATIONS = {"cop_dev": ("cop", False), "supply_dev": ("supply_temp", False),
                "indoor_dev": ("indoor_temp", False), "vibration_dev": ("vibration", False),
                "cop_load_resid": ("cop", True), "power_load_resid": ("power", True)}
# abnormality indicator -> (deviation, direction that is bad)
ABNORMAL = {"vibration_high": ("vibration_dev", 1), "cop_low": ("cop_dev", -1), "supply_high": ("supply_dev", 1)}

MEANING = {
    "outdoor_temp": "outdoor air temperature", "indoor_temp": "indoor space temperature",
    "humidity": "relative humidity", "load": "compressor load as a share of available capacity",
    "supply_temp": "supply air temperature", "return_temp": "return air temperature",
    "power": "electrical power drawn", "cop": "efficiency (cooling out / electricity in)",
    "vibration": "vibration level of the machine",
    "cooling_dt": "temperature the air gives up across the system",
    "outdoor_indoor_dt": "heat pressure on the building",
    "power_per_load": "electricity needed per point of load", "cooling_output_kw": "cooling being delivered",
    "output_per_load": "delivered cooling per point of load, close to available capacity here",
    "cop_dev": "efficiency beyond what the weather explains",
    "supply_dev": "supply air warmth beyond what the weather explains",
    "indoor_dev": "indoor warmth beyond what the weather explains",
    "vibration_dev": "vibration beyond what the weather explains",
    "cop_load_resid": "efficiency beyond what weather and load explain",
    "power_load_resid": "power draw beyond what weather and load explain",
}


def physical_signals(data):
    """Renamed sensors plus the physical differentials and ratios. Row by row, no history."""
    s = data[SENSORS].rename(columns=SHORT).copy()
    s["cooling_dt"] = s["return_temp"] - s["supply_temp"]
    s["outdoor_indoor_dt"] = s["outdoor_temp"] - s["indoor_temp"]
    s["power_per_load"] = s["power"] / s["load"]
    s["cooling_output_kw"] = s["power"] * s["cop"]
    s["output_per_load"] = s["cooling_output_kw"] / s["load"]
    return s


def design(signals, with_load):
    """Inputs of the expected-reading regressions: weather, time of day and optionally load."""
    hour = 2 * np.pi * (signals.index.hour + signals.index.minute / 60) / 24
    columns = [np.ones(len(signals)), signals["outdoor_temp"], signals["outdoor_temp"] ** 2, signals["humidity"],
               np.sin(hour), np.cos(hour)]
    if with_load:
        columns += [signals["load"], signals["load"] ** 2]
    return np.column_stack(columns)


def healthy_rows(data, targets):
    recent_fault = window_count(data["Fault"].fillna(0), behind=2 * DAY) > 0
    return (targets["scored"] & (targets["split"] == "train") & (targets["label"] == 0)).to_numpy() \
        & ~recent_fault & (data["n_imputed"] == 0).to_numpy()


def deviations(signals, coefficients):
    return {name: signals[signal] - design(signals, with_load) @ coefficients[name]
            for name, (signal, with_load) in EXPECTATIONS.items()}


def fit_feature_params(data, targets):
    """Learn expected-reading coefficients and abnormality limits from healthy training rows."""
    signals, healthy = physical_signals(data), healthy_rows(data, targets)
    coefficients = {}
    for name, (signal, with_load) in EXPECTATIONS.items():
        x, y = design(signals, with_load)[healthy], signals[signal].to_numpy(dtype=float)[healthy]
        ok = ~np.isnan(y) & ~np.isnan(x).any(axis=1)
        coefficients[name] = np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]
    deviation = deviations(signals, coefficients)
    limits = {name: float(np.nanquantile(direction * deviation[source].to_numpy()[healthy], 0.95))
              for name, (source, direction) in ABNORMAL.items()}
    return {"coefficients": coefficients, "limits": limits, "healthy_rows": int(healthy.sum())}


def rolling(series, days):
    window = int(days * DAY)
    return series.rolling(window, min_periods=window // 2)


def rolling_slope(series, days):
    """Least-squares slope per day over a trailing window, ignoring missing rows."""
    window = int(days * DAY)
    x = pd.Series(np.arange(len(series)) / DAY, index=series.index).where(series.notna())
    total = lambda v: v.rolling(window, min_periods=1).sum()
    n = total(series.notna().astype(float))
    sx, sy, sxx, sxy = total(x), total(series), total(x * x), total(x * series)
    return ((n * sxy - sx * sy) / (n * sxx - sx**2)).where(n >= window // 2)


def build_features(data, params):
    """Return (features, dictionary). Both are filled by the same calls, so they cannot disagree."""
    signals = physical_signals(data)
    for name, value in deviations(signals, params["coefficients"]).items():
        signals[name] = value
    columns, rows = {}, []

    def tags(source):
        found = []
        if source in ("load", "power_per_load") or EXPECTATIONS.get(source, ("", False))[1]:
            found.append("load")
        if source in ("output_per_load", "cooling_output_kw"):
            found.append("capacity_ratio")
        return found

    def add(name, value, group, calculation, meaning, window, contribution, limitation, source=None):
        columns[name] = value
        rows.append({"feature": name, "group": group, "calculation": calculation, "meaning": meaning,
                     "window": window, "expected_contribution": contribution, "limitation": limitation,
                     "tags": " ".join(tags(source or name))})

    # current readings and physical relationships
    for name in SHORT.values():
        add(name, signals[name], "sensor", "cleaned reading", MEANING[name], "current",
            "operating state and context for the other features", "mostly follows weather and time of day")
    physical = {
        "cooling_dt": ("return_temp - supply_temp", "falls when less heat is removed", "no airflow sensor, so not a heat balance"),
        "outdoor_indoor_dt": ("outdoor_temp - indoor_temp", "separates hot days from weak cooling", "mostly weather"),
        "power_per_load": ("power / load", "rises with fouling and other efficiency loss", "also moves with COP at part load"),
        "cooling_output_kw": ("power x cop", "demand actually met", "noise of two sensors multiplies"),
        "output_per_load": ("power x cop / load", "falls when capacity is lost",
                            "equals capacity because of how the simulator defines load"),
    }
    for name, (calculation, contribution, limitation) in physical.items():
        add(name, signals[name], "physical", calculation, MEANING[name], "current", contribution, limitation)
    for name, (signal, with_load) in EXPECTATIONS.items():
        inputs = "outdoor temp, its square, humidity, hour" + (", load, load squared" if with_load else "")
        add(name, signals[name], "residual", f"{signal} - linear expectation from {inputs}", MEANING[name], "current",
            "removes normal operating variation so deterioration stands out",
            "linear fit on healthy training rows; unseen conditions look abnormal")

    # calendar
    hour = 2 * np.pi * (data.index.hour + data.index.minute / 60) / 24
    for name, value, calculation in [("hour_sin", np.sin(hour), "sin(2 pi hour / 24)"),
                                     ("hour_cos", np.cos(hour), "cos(2 pi hour / 24)"),
                                     ("is_weekend", (data.index.day_of_week >= 5).astype(float), "Saturday or Sunday")]:
        add(name, pd.Series(value, index=data.index), "calendar", calculation, "time of day or week", "current",
            "normal daily and weekly pattern", "no date or season feature, to avoid learning the fault schedule")

    # data quality
    for name, value, calculation, window in [
            ("suspect_spike", data["n_suspect_spike"], "sensors flagged for a sudden jump", "current vs previous 2 h"),
            ("suspect_frozen", data["n_suspect_frozen"], "sensors repeating one value for 2 h or more", "2 h"),
            ("imputed_24h", rolling(data["n_imputed"], 1).sum(), "filled values in the last day", "24 h")]:
        add(name, value.astype(float), "quality", calculation, "how far to trust the readings", window,
            "lets a model discount doubtful readings", "data quality is injected at random here, so little signal is expected")

    # temporal
    for name in ["vibration", "cop", "supply_temp"]:
        for label, steps in [("1h", 4), ("6h", 24), ("1d", DAY)]:
            add(f"{name}_lag_{label}", signals[name].shift(steps), "lag", f"{name} {label} earlier", MEANING[name], label,
                "lets a model compare now with the recent past", "raw lag, so weather and noise remain", name)

    daily = {name: rolling(signals[name], 1).mean() for name in
             ["vibration", "cop_dev", "supply_dev", "indoor_dev", "power_per_load", "output_per_load", "cooling_dt"]}
    for name, value in daily.items():
        add(f"{name}_mean_24h", value, "rolling", f"mean of {name}, last 24 h", MEANING[name], "24 h",
            "removes the daily cycle and most noise", "reacts about half a day late", name)
    for name in ["vibration", "cop_dev"]:
        add(f"{name}_std_24h", rolling(signals[name], 1).std(), "rolling", f"standard deviation of {name}, last 24 h",
            f"variability of {MEANING[name]}", "24 h", "erratic behaviour can precede a mechanical fault",
            "also rises during harmless disturbances", name)
    weekly = {name: rolling(signals[name], 7).mean() for name in
              ["vibration", "cop_dev", "supply_dev", "power_per_load", "output_per_load"]}
    for name, value in weekly.items():
        add(f"{name}_mean_7d", value, "rolling", f"mean of {name}, last 7 days", MEANING[name], "7 d",
            "sustained level; short dips are diluted", "slow to react, and keeps a repaired fault for a week", name)

    # degradation
    for name in ["vibration", "cop_dev", "supply_dev", "output_per_load"]:
        for days in [3, 7]:
            level = daily[name]
            add(f"{name}_change_{days}d", level - level.shift(days * DAY), "change",
                f"24 h mean now minus 24 h mean {days} days earlier", f"rate of change of {MEANING[name]}",
                f"{days + 1} d", "deterioration shows as a persistent one-way change",
                "a step (set point, dip) also looks like change", name)
    for name in ["vibration", "cop_dev", "supply_dev"]:
        for days in [3, 7]:
            add(f"{name}_slope_{days}d", rolling_slope(signals[name], days), "trend",
                f"least-squares slope of {name} per day", f"trend of {MEANING[name]}", f"{days} d",
                "gradual degradation gives a steady slope", "a single step inside the window also gives a slope", name)
    for name in ["vibration", "cop_dev", "supply_dev"]:
        add(f"{name}_24h_minus_7d", daily[name] - weekly[name], "short_long", "24 h mean minus 7 day mean",
            f"recent departure in {MEANING[name]}", "7 d", "picks up acceleration",
            "returns to zero if the change stops", name)
    for name, (source, direction) in ABNORMAL.items():
        beyond = (direction * signals[source] > params["limits"][name]).astype(float).where(signals[source].notna())
        add(f"{name}_share_3d", rolling(beyond, 3).mean(), "sustained",
            f"share of the last 3 days with {source} beyond the healthy 95th percentile", "how long abnormality has lasted",
            "3 d", "separates a spike from a lasting problem", "the limit comes from one year of healthy data", source)
    ratio = rolling(signals["vibration"], 1).std() / rolling(signals["vibration"], 7).std()
    add("vibration_std_ratio", ratio, "short_long", "24 h std of vibration / 7 day std", "change in variability", "7 d",
        "vibration becomes erratic as parts wear", "noisy when the weekly spread is small", "vibration")

    features = pd.DataFrame(columns, index=data.index).astype("float32")
    features[data["is_gap"]] = np.nan          # no reading, no features
    return features, pd.DataFrame(rows)


def feature_set(dictionary, variant="all"):
    """Feature names for the ablation: all, no_ratio (b), or no_load (c)."""
    drop = {"all": set(), "no_ratio": {"capacity_ratio"}, "no_load": {"capacity_ratio", "load"}}[variant]
    keep = dictionary["tags"].fillna("").map(lambda t: not drop & set(t.split()))
    return list(dictionary.loc[keep, "feature"])


def prepare(raw, splits, params=None):
    """Raw readings to (cleaned data, targets, features, dictionary, params).

    With `params` given (a frozen pipeline) nothing is fitted.
    """
    data, _, cleaning = clean(raw, params["cleaning"] if params else None)
    targets = target_table(data, splits)
    feature_params = params["features"] if params else fit_feature_params(data, targets)
    features, dictionary = build_features(data, feature_params)
    return data, targets, features, dictionary, {"cleaning": cleaning, "features": feature_params}


def main():
    config = load_config()
    data, targets, features, dictionary, params = prepare(load_raw(), config["splits"])
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([targets[["split", "label", "scored"]], data["Fault"], features], axis=1)
    table.to_csv(out / "features.csv.gz", date_format="%Y-%m-%d %H:%M", lineterminator="\n",
                 float_format="%.6g", compression={"method": "gzip", "mtime": 0})

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(params, ROOT / "models" / "preprocessing.joblib")
    dictionary.to_csv(ROOT / "outputs" / "metrics" / "feature_dictionary.csv", index=False, lineterminator="\n")
    lines = ["# Feature dictionary", "",
             f"{len(dictionary)} features, produced by `src/features.py`. Every window is trailing: it ends at the current reading.",
             "Tags: `load` = uses the load reading; `capacity_ratio` = delivered cooling or output per load.", "",
             "| " + " | ".join(dictionary.columns) + " |", "|" + "---|" * len(dictionary.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in dictionary.itertuples(index=False)]
    (ROOT / "docs" / "feature_dictionary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print("features", features.shape, "| healthy rows used for fitting", params["features"]["healthy_rows"])
    for variant in ["all", "no_ratio", "no_load"]:
        print(variant, len(feature_set(dictionary, variant)))
    for name in config["splits"]:
        part = targets[targets["split"] == name]
        print(name, "rows", len(part), "scored", int(part["scored"].sum()),
              "positive %.1f%%" % (100 * part.loc[part["scored"], "label"].mean()), "onsets", int(part["onset"].sum()),
              "unknown", int(part["label"].isna().sum()), "warmup", WARMUP if name == "train" else 0)
    scored = features[targets["scored"]]
    print("max missing share among scored rows:", round(float(scored.isna().mean().max()), 4), scored.isna().mean().idxmax())


if __name__ == "__main__":
    main()
