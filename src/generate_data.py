"""Synthetic HVAC chiller data generator (see docs/data_generation_spec.md).

One continuous series for one simulated chiller. Every number is in config/generation_config.json.

    python src/generate_data.py                 # writes data/raw/<version> and data/metadata/<version>
    python src/generate_data.py --seed 7 --out some_folder
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
STEPS_PER_HOUR = 4
STEPS_PER_DAY = 96
SENSORS = [
    "Outdoor_Temp_C", "Indoor_Temp_C", "Humidity_%", "Chiller_Load_%", "Supply_Air_Temp_C",
    "Return_Air_Temp_C", "Power_kW", "COP", "Vibration_mm_s",
]
COLUMNS = ["Timestamp", *SENSORS, "Fault"]
EFFECTS = ["vibration", "variability", "efficiency_loss", "capacity_loss", "supply_temp", "indoor_temp"]
STREAMS = ["weather", "occupancy", "process", "sensors", "faults", "disturbances", "corruption"]


# ---------------------------------------------------------------- helpers
def make_streams(seed):
    """One seed, one independent generator per concern; nothing re-seeds later."""
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, children)}


def ar1(rng, n, phi, sigma):
    """Autoregressive noise x_t = phi*x_(t-1) + e_t with stationary standard deviation sigma."""
    noise = rng.normal(0, sigma * np.sqrt(1 - phi**2), n)
    noise[0] = rng.normal(0, sigma)
    return lfilter([1.0], [1.0, -phi], noise)


def daily_ar1(rng, n, phi, sigma):
    """Slow drift: one AR(1) value per day, linearly interpolated to 15 minutes."""
    days = n // STEPS_PER_DAY + 2
    position = np.arange(n) / STEPS_PER_DAY
    return np.interp(position, np.arange(days), ar1(rng, days, phi, sigma))


def trailing_average(x, tau_hours):
    """Causal exponential average, used for thermal inertia."""
    alpha = 1 - np.exp(-1 / (tau_hours * STEPS_PER_HOUR))
    y, _ = lfilter([alpha], [1.0, alpha - 1], x, zi=[(1 - alpha) * x[0]])
    return y


def trapezoid(length, ramp):
    """Shape that rises over `ramp` samples, holds at 1, then falls."""
    k = np.arange(length)
    return np.clip(np.minimum((k + 1) / ramp, (length - k) / ramp), 0, 1)


def uniform(rng, bounds):
    return float(rng.uniform(*bounds))


def steps(hours):
    return max(1, int(round(hours * STEPS_PER_HOUR)))


# ---------------------------------------------------------------- fault scenarios
def degradation_profile(rng, length, severity, shape):
    """Hidden degradation d rising towards `severity`, with temporary partial recoveries."""
    d = severity * (np.arange(1, length + 1) / length) ** shape
    for _ in range(rng.integers(0, 3)):
        dip = int(rng.integers(6, 49)) * STEPS_PER_HOUR
        if dip < 0.5 * length:
            start = int(uniform(rng, (0.3, 0.85)) * (length - dip))
            d[start : start + dip] *= 1 - uniform(rng, (0.3, 0.6)) * trapezoid(dip, 8)
    return d * (1 + ar1(rng, length, 0.95, 0.04))


def mechanical_degradation(rng, config):
    """Vibration level and variability rise; efficiency and (slightly) capacity fall."""
    return {key: uniform(rng, config["fault_effects"]["mechanical"][key]) for key in EFFECTS}


def heat_transfer_degradation(rng, config):
    """Fouling-like pattern: efficiency and capacity fall, supply air warms a little."""
    return {key: uniform(rng, config["fault_effects"]["heat_transfer"][key]) for key in EFFECTS}


def cooling_performance_degradation(rng, config):
    """Cooling capacity falls, so supply and indoor temperatures rise."""
    return {key: uniform(rng, config["fault_effects"]["cooling"][key]) for key in EFFECTS}


FAULT_SCENARIOS = {
    "mechanical": mechanical_degradation,
    "heat_transfer": heat_transfer_degradation,
    "cooling": cooling_performance_degradation,
}


def simulate_fault_episodes(index, config, rng):
    """Degradation -> failure (Fault = 1) -> maintenance recovery, for each scheduled event."""
    n = len(index)
    settings = config["degradation"]
    effects = {key: np.zeros(n) for key in EFFECTS}
    fault = np.zeros(n, dtype=int)
    hidden = np.zeros(n)
    unsettled = np.zeros(n)
    records, residuals = [], []

    for event in config["events"]:
        onset = index.get_loc(pd.Timestamp(event["onset"]))
        start = onset - event["degradation_days"] * STEPS_PER_DAY
        end = onset + event["fault_hours"] * STEPS_PER_HOUR
        coefficients = FAULT_SCENARIOS[event["type"]](rng, config)
        severity = uniform(rng, settings["severity"])
        shape = uniform(rng, settings["shape"])

        d = np.zeros(n)
        d[start:onset] = degradation_profile(rng, onset - start, severity, shape)
        level = severity * uniform(rng, settings["fault_boost"])
        d[onset:end] = level * (1 + ar1(rng, end - onset, 0.9, 0.05))
        fault[onset:end] = 1

        recovery = int(rng.integers(*settings["recovery_hours"], endpoint=True)) * STEPS_PER_HOUR
        residual = uniform(rng, settings["residual"])
        recovery_shape = str(rng.choice(["exponential", "linear"]))
        x = np.arange(recovery) / recovery
        decay = np.exp(-4 * x) if recovery_shape == "exponential" else 1 - x
        d[end : end + recovery] = residual + (level - residual) * decay
        unsettled[end : end + recovery] = decay

        for key in EFFECTS:
            effects[key] += coefficients[key] * d
        hidden += d
        residuals.append((end + recovery, coefficients, residual, uniform(rng, settings["vibration_baseline_shift"])))
        records.append({
            "event_id": event["id"], "type": event["type"],
            "degradation_start": index[start], "onset": index[onset], "fault_end": index[end],
            "recovery_end": index[end + recovery], "severity": round(severity, 3), "shape": round(shape, 3),
            "recovery_shape": recovery_shape, "residual": round(residual, 3),
            **{f"effect_{key}": round(value, 3) for key, value in coefficients.items()},
        })

    # A repair is imperfect: the small residual lasts until the next maintenance visit.
    visit_ends = [index.get_loc(r["fault_end"]) for r in records] + [n]
    for i, (recovery_end, coefficients, residual, shift) in enumerate(residuals):
        until = visit_ends[i + 1]
        for key in EFFECTS:
            effects[key][recovery_end:until] += coefficients[key] * residual
        effects["vibration"][recovery_end:until] += shift

    return effects, fault, hidden, unsettled, records


# ---------------------------------------------------------------- non-fault abnormalities
def split_ranges(index, config):
    return [(index.searchsorted(pd.Timestamp(a)), index.searchsorted(pd.Timestamp(b))) for a, b in config["splits"].values()]


def random_start(rng, i, length, ranges, n):
    """The first three events of each kind cover train, validation and test; the rest fall anywhere."""
    low, high = ranges[i] if i < len(ranges) else (0, n)
    return int(rng.integers(low, high - length))


def temporary_abnormalities(index, config, rng, episodes):
    """Disturbances that change sensor readings without leading to a fault."""
    n, ranges, spec = len(index), split_ranges(index, config), config["disturbances"]
    extra = {name: np.zeros(n) for name in ["heat_c", "occupancy", "demand", "vibration", "efficiency_loss",
                                            "capacity_loss", "supply_temp", "indoor_temp"]}
    bias = {sensor: np.zeros(n) for sensor in config["sensor_bias_size"]}
    records = []

    def record(kind, start, end, size, sensor=""):
        records.append({"kind": kind, "start": index[start], "end": index[end - 1], "size": round(size, 3), "sensor": sensor})

    targets = {"heatwave": "heat_c", "high_occupancy": "occupancy", "sudden_demand": "demand",
               "vibration_spike": "vibration", "efficiency_dip": "efficiency_loss", "capacity_dip": "capacity_loss"}
    for kind, target in targets.items():
        if "placement" in spec[kind]:
            continue          # sustained dips are placed below, away from real faults
        for i in range(spec[kind]["count"]):
            length = steps(uniform(rng, spec[kind]["hours"]))
            start = random_start(rng, i, length, ranges, n)
            size = uniform(rng, spec[kind]["size"])
            ramp = 1 if kind in ("sudden_demand", "vibration_spike") else min(STEPS_PER_DAY, length // 4)
            extra[target][start : start + length] += size * trapezoid(length, max(1, ramp))
            record(kind, start, start + length, size)

    for i in range(spec["sensor_bias"]["count"]):
        length = steps(uniform(rng, spec["sensor_bias"]["hours"]))
        start = random_start(rng, i, length, ranges, n)
        sensor = str(rng.choice(list(bias)))
        size = uniform(rng, config["sensor_bias_size"][sensor]) * float(rng.choice([-1, 1]))
        bias[sensor][start : start + length] += size
        record("sensor_bias", start, start + length, size, sensor)

    # False precursors look like early degradation but recover without a fault. They are kept
    # away from real episodes and from the 14 days before any onset.
    free = np.ones(n, dtype=bool)
    margin = 2 * STEPS_PER_DAY
    for episode in episodes:
        first = min(episode["degradation_start"], episode["onset"] - pd.Timedelta(days=14))
        low = max(0, index.searchsorted(first) - margin)
        free[low : index.searchsorted(episode["recovery_end"]) + margin] = False

    precursor = {key: np.zeros(n) for key in EFFECTS}
    precursor_d = np.zeros(n)
    fall = 2 * STEPS_PER_DAY
    for i in range(spec["false_precursor"]["count"]):
        low, high = ranges[i] if i < len(ranges) else (0, n)
        rise = int(rng.integers(*spec["false_precursor"]["days"], endpoint=True)) * STEPS_PER_DAY
        while True:
            total = rise + fall
            used = np.concatenate([[0], np.cumsum(~free)])
            candidates = np.flatnonzero((used[total:] - used[:-total]) == 0)
            candidates = candidates[(candidates >= low) & (candidates + total <= high)]
            if len(candidates) or rise <= 3 * STEPS_PER_DAY:
                break
            rise -= STEPS_PER_DAY
        if not len(candidates):
            raise ValueError(f"No free window for false precursor {i + 1}")
        start = int(rng.choice(candidates))
        fault_type = str(rng.choice(list(FAULT_SCENARIOS)))
        coefficients = FAULT_SCENARIOS[fault_type](rng, config)
        peak = uniform(rng, spec["false_precursor"]["size"])
        d = np.concatenate([degradation_profile(rng, rise, peak, uniform(rng, (1.0, 2.0))), np.linspace(peak, 0, fall)])
        for key in EFFECTS:
            precursor[key][start : start + total] += coefficients[key] * d
        precursor_d[start : start + total] += d
        free[max(0, start - margin) : start + total + margin] = False
        record("false_precursor", start, start + total, peak, fault_type)

    records += sustained_dips(index, config, rng, episodes, extra, ranges)
    records += setpoint_changes(index, config, rng, extra, ranges)
    return extra, bias, precursor, precursor_d, records


def fault_free_mask(index, episodes, keep_out_of_warning_window):
    """Rows clear of every degradation-to-recovery period (and optionally the 14 days before onset)."""
    free = np.ones(len(index), dtype=bool)
    for episode in episodes:
        first = episode["degradation_start"]
        if keep_out_of_warning_window:
            first = min(first, episode["onset"] - pd.Timedelta(days=14))
        low = max(0, index.searchsorted(first) - STEPS_PER_DAY)
        free[low : index.searchsorted(episode["recovery_end"]) + STEPS_PER_DAY] = False
    return free


def dip_shape(length, rise, recovery):
    """Gradual or sudden onset, then a step, linear or exponential recovery."""
    shape = np.ones(length)
    shape[:rise] = np.arange(1, rise + 1) / rise
    fall = max(1, int(0.3 * length))
    x = np.arange(1, fall + 1) / fall
    if recovery == "linear":
        shape[-fall:] *= 1 - x
    elif recovery == "exponential":
        shape[-fall:] *= np.exp(-3 * x)
    return shape


def sustained_dips(index, config, rng, episodes, extra, ranges):
    """Temporary efficiency and capacity losses that never coincide with a real fault episode.

    The first of each kind in every split also stays outside the 14-day warning window, so each
    split has harmless dips carrying the label 0.
    """
    records, used = [], np.zeros(len(index), dtype=bool)
    for kind in ["efficiency_dip", "capacity_dip"]:
        spec = config["disturbances"][kind]
        if "placement" not in spec:
            continue
        for i in range(spec["count"]):
            length = steps(uniform(rng, spec["hours"]))
            low, high = ranges[i] if i < len(ranges) else (0, len(index))
            free = fault_free_mask(index, episodes, keep_out_of_warning_window=i < len(ranges)) & ~used
            blocked = np.concatenate([[0], np.cumsum(~free)])
            candidates = np.flatnonzero((blocked[length:] - blocked[:-length]) == 0)
            candidates = candidates[(candidates >= low) & (candidates + length <= high)]
            if not len(candidates):
                raise ValueError(f"No fault-free window for {kind} {i + 1}")
            start = int(rng.choice(candidates))
            used[max(0, start - STEPS_PER_DAY) : start + length + STEPS_PER_DAY] = True

            size = uniform(rng, spec["size"])
            rise = min(length // 2, steps(uniform(rng, spec["rise_hours"])))
            recovery = str(rng.choice(spec["recovery"]))
            shape = dip_shape(length, rise, recovery)
            extra[spec["effect"]][start : start + length] += size * shape
            side = {name: uniform(rng, bounds) for name, bounds in spec["side_effects"].items()}
            for name, value in side.items():
                extra[name][start : start + length] += value * shape
            records.append({"kind": kind, "start": index[start], "end": index[start + length - 1],
                            "size": round(size, 3), "sensor": "", "rise_hours": rise / STEPS_PER_HOUR,
                            "recovery": recovery, **{f"side_{k}": round(v, 3) for k, v in side.items()}})
    return records


def setpoint_changes(index, config, rng, extra, ranges):
    """Operators raise or lower the supply set point for days: normal practice, not a fault."""
    spec = config["disturbances"].get("setpoint_change")
    if spec is None:
        return []
    records, n = [], len(index)
    for i in range(spec["count"]):
        length = steps(uniform(rng, spec["hours"]))
        start = random_start(rng, i, length, ranges, n)
        offset = uniform(rng, spec["size"]) * float(rng.choice([-1, 1]))
        shape = trapezoid(length, steps(uniform(rng, spec["ramp_hours"])))
        extra["supply_temp"][start : start + length] += offset * shape
        extra["efficiency_loss"][start : start + length] -= offset * spec["efficiency_per_degree"] * shape
        records.append({"kind": "setpoint_change", "start": index[start], "end": index[start + length - 1],
                        "size": round(offset, 3), "sensor": "Supply_Air_Temp_C"})
    return records


# ---------------------------------------------------------------- normal operation
def simulate_weather(index, config, rng, heat_c):
    """Daily and seasonal cycles plus correlated day-to-day and short-term variation."""
    w, n = config["weather"], len(index)
    hour = index.hour + index.minute / 60
    season = w["seasonal_amplitude_c"] * np.cos(2 * np.pi * (index.day_of_year - w["peak_day_of_year"]) / 365)
    daily = w["daily_amplitude_c"] * np.cos(2 * np.pi * (hour - w["peak_hour"]) / 24)
    outdoor = w["mean_c"] + np.asarray(season) + np.asarray(daily) + daily_ar1(rng, n, 0.7, 1.2) + ar1(rng, n, 0.95, 0.4) + heat_c
    humidity = w["humidity_mean"] - w["humidity_per_degree"] * np.asarray(daily) + daily_ar1(rng, n, 0.6, 7) + ar1(rng, n, 0.9, 2)
    return outdoor, np.clip(humidity, 25, 98)


def simulate_occupancy(index, config, rng, extra):
    """Mixed-use building occupied round the clock; 1.0 is a normal weekday peak."""
    o = config["occupancy"]
    hour = np.asarray(index.hour + index.minute / 60)
    peak = np.where(index.day_of_week < 5, o["weekday_peak"], o["weekend_peak"])
    share = np.interp(hour, [0, 7, 9, 18, 21, 24], [0, 0, 1, 1, 0, 0])
    occupancy = o["night"] + (peak - o["night"]) * share + ar1(rng, len(index), 0.9, 0.04) + extra
    return np.clip(occupancy, 0, 1.3)


def normal_operation(outdoor, humidity, occupancy, effects, extra, config, rng):
    """Demand -> available capacity -> load -> efficiency -> power -> temperatures and vibration.

    `effects` (faults) and `extra` (disturbances) are zero for a healthy, undisturbed machine.
    """
    c, n = config["chiller"], len(outdoor)
    outdoor_lag = trailing_average(outdoor, 2)

    dem = c["demand"]
    demand = (dem["base"] + dem["per_degree_above_24"] * (outdoor_lag - 24) + dem["occupancy"] * occupancy
              + dem["humidity"] * (humidity - 60) / 100 + ar1(rng, n, 0.9, dem["noise_sigma"]))
    demand = np.clip(demand * (1 + extra["demand"]), 0.15, None)

    capacity = (c["rated_capacity_kw"]
                * (1 - c["capacity_derate_per_degree_above_30"] * np.clip(outdoor - 30, 0, None))
                * (1 + daily_ar1(rng, n, 0.8, c["capacity_drift_sigma"]))
                * (1 - effects["capacity_loss"] - extra["capacity_loss"]))
    demand_kw = demand * c["rated_capacity_kw"]
    load = np.minimum(demand_kw / capacity, 1.0)          # saturates when demand exceeds capacity
    cooling_kw = load * capacity                          # delivered = min(demand, capacity)
    unmet = np.clip(demand_kw - capacity, 0, None) / c["rated_capacity_kw"]

    k = c["cop"]
    cop = (k["reference"]
           * (1 - k["part_load_curvature"] * (load - k["optimum_part_load"]) ** 2)
           * (1 - k["per_degree"] * (outdoor - k["reference_outdoor_c"]))
           * (1 + daily_ar1(rng, n, 0.8, k["drift_sigma"]))
           * (1 - effects["efficiency_loss"] - extra["efficiency_loss"]))
    power = cooling_kw / cop

    supply = c["supply_setpoint_c"] - 2.0 * (demand - 0.62) + 6 * unmet + effects["supply_temp"] + extra["supply_temp"]
    indoor = trailing_average(c["indoor_base_c"] + 0.06 * (outdoor_lag - 28) + 0.6 * (occupancy - 0.5)
                              + 8 * unmet + effects["indoor_temp"] + extra["indoor_temp"], 1)

    v = c["vibration"]
    vibration = (v["base"] + v["per_part_load"] * load + daily_ar1(rng, n, 0.85, v["drift_sigma"]) + effects["vibration"]
                 + extra["vibration"] + rng.normal(0, 1, n) * v["noise_sigma"] * (1 + effects["variability"]))

    return pd.DataFrame({
        "Outdoor_Temp_C": outdoor, "Indoor_Temp_C": indoor, "Humidity_%": humidity, "Chiller_Load_%": 100 * load,
        "Supply_Air_Temp_C": supply, "Return_Air_Temp_C": indoor + c["return_offset_c"], "Power_kW": power,
        "COP": cop, "Vibration_mm_s": vibration,
        "demand_kw": demand_kw, "capacity_kw": capacity, "cooling_kw": cooling_kw,
    })


def measure(true, bias, unsettled, config, rng):
    """Add sensor noise, bias and post-repair jitter, then round to sensor resolution."""
    n = len(true)
    measured = pd.DataFrame(index=true.index)
    jitter = {"Vibration_mm_s": 0.15, "Supply_Air_Temp_C": 0.4, "Power_kW": 12.0}
    for sensor in SENSORS:
        spec = config["sensors"][sensor]
        value = true[sensor].to_numpy() + bias.get(sensor, 0)
        if "noise_fraction" in spec:
            value = value * (1 + rng.normal(0, spec["noise_fraction"], n))
        else:
            value = value + rng.normal(0, spec["noise_sigma"], n)
        if sensor in jitter:
            value = value + jitter[sensor] * unsettled * rng.normal(0, 1, n)
        measured[sensor] = np.round(value, spec["decimals"])
    measured["Chiller_Load_%"] = measured["Chiller_Load_%"].clip(0, 100)
    measured["Humidity_%"] = measured["Humidity_%"].clip(0, 100)
    measured["Vibration_mm_s"] = measured["Vibration_mm_s"].clip(lower=0.05)
    return measured


# ---------------------------------------------------------------- data quality corruption
def corrupt(clean, config, rng):
    """Inject data quality problems into a copy of the clean readings and log every one."""
    spec = config["corruption"]
    data = clean.copy()
    data[SENSORS] = data[SENSORS].astype(float)
    n, std = len(data), clean[SENSORS].std()
    used = np.zeros((n, len(SENSORS)), dtype=bool)
    log = []

    def change(rows, j, values, issue):
        sensor = SENSORS[j]
        for row, value in zip(rows, values):
            log.append({"Timestamp": data.at[row, "Timestamp"], "column": sensor, "issue": issue,
                        "original_value": clean.at[row, sensor], "new_value": value})
            data.at[row, sensor] = value
        used[rows, j] = True

    def free_block(length):
        while True:
            row, j = int(rng.integers(0, n - length)), int(rng.integers(len(SENSORS)))
            if not used[row : row + length, j].any():
                return np.arange(row, row + length), j

    for _ in range(spec["frozen"]["count"]):
        rows, j = free_block(steps(uniform(rng, spec["frozen"]["hours"])))
        change(rows, j, np.full(len(rows), data.at[rows[0], SENSORS[j]]), "frozen")

    for _ in range(spec["outlier_count"]):
        rows, j = free_block(1)
        offset = uniform(rng, spec["outlier_std_multiple"]) * std[SENSORS[j]] * float(rng.choice([-1, 1]))
        change(rows, j, [round(data.at[rows[0], SENSORS[j]] + offset, 2)], "outlier")

    invalid = {"Power_kW": [-50.0, -999.0], "Humidity_%": [130.0, -999.0], "COP": [0.0, 22.0],
               "Vibration_mm_s": [-1.0], "Supply_Air_Temp_C": [-999.0]}
    for _ in range(spec["invalid_count"]):
        while True:
            rows, j = free_block(1)
            if SENSORS[j] in invalid:
                break
        change(rows, j, [float(rng.choice(invalid[SENSORS[j]]))], "invalid")

    for _ in range(spec["missing_blocks"]["count"]):
        rows, j = free_block(int(rng.integers(*spec["missing_blocks"]["samples"], endpoint=True)))
        change(rows, j, np.full(len(rows), np.nan), "missing")
    already = sum(1 for entry in log if entry["issue"] == "missing")
    for _ in range(int(spec["missing_fraction"] * n * len(SENSORS)) - already):
        rows, j = free_block(1)
        change(rows, j, [np.nan], "missing")

    # Whole-row gaps, kept clear of fault onsets so no onset is hidden.
    onsets = [data["Timestamp"].searchsorted(pd.Timestamp(e["onset"])) for e in config["events"]]
    clearance = steps(spec["gap_clearance_from_onset_hours"])
    removed = np.zeros(n, dtype=bool)
    for hours in spec["gap_hours"]:
        length = steps(hours)
        while True:
            start = int(rng.integers(STEPS_PER_DAY, n - length - STEPS_PER_DAY))
            near_onset = any(start - clearance <= o <= start + length + clearance for o in onsets)
            if not near_onset and not removed[start - 1 : start + length + 1].any():
                break
        removed[start : start + length] = True
        for row in range(start, start + length):
            log.append({"Timestamp": data.at[row, "Timestamp"], "column": "*", "issue": "gap"})

    # Duplicated timestamps: half exact copies, half with slightly different readings.
    rows = rng.choice(np.flatnonzero(~removed), spec["duplicate_count"], replace=False)
    copies = data.loc[rows].copy()
    for i, row in enumerate(rows):
        exact = i % 2 == 0
        if not exact:
            copies.loc[row, SENSORS] = (copies.loc[row, SENSORS].astype(float) * (1 + rng.normal(0, 0.005))).round(2)
        log.append({"Timestamp": data.at[row, "Timestamp"], "column": "*",
                    "issue": "duplicate_exact" if exact else "duplicate_conflicting"})

    data = pd.concat([data[~removed], copies]).sort_values("Timestamp", kind="stable").reset_index(drop=True)
    return data, pd.DataFrame(log)


# ---------------------------------------------------------------- pipeline
def scenario_table(index, episodes, disturbances, hidden):
    """Per-timestamp scenario label. Analysis only: never a model input."""
    table = pd.DataFrame({"Timestamp": index, "scenario": "normal", "phase": "healthy", "event_id": "",
                          "hidden_degradation": np.round(hidden, 4)})
    for d in disturbances:
        rows = (index >= d["start"]) & (index <= d["end"])
        table.loc[rows, ["scenario", "phase"]] = ["temporary_abnormality", d["kind"]]
    for e in episodes:
        for phase, a, b in [("degradation", "degradation_start", "onset"), ("fault", "onset", "fault_end"),
                            ("recovery", "fault_end", "recovery_end")]:
            rows = (index >= e[a]) & (index < e[b])
            table.loc[rows, ["scenario", "phase", "event_id"]] = [e["type"], phase, e["event_id"]]
    return table


def generate(config, seed=None):
    """Run the whole simulation and return every table without writing files."""
    seed = config["seed"] if seed is None else seed
    period = config["period"]
    index = pd.date_range(period["start"], period["end"], freq=period["freq"])
    rng = make_streams(seed)

    effects, fault, hidden, unsettled, episodes = simulate_fault_episodes(index, config, rng["faults"])
    extra, bias, precursor, precursor_d, disturbances = temporary_abnormalities(index, config, rng["disturbances"], episodes)
    for key in EFFECTS:
        effects[key] = effects[key] + precursor[key]
    hidden = hidden + precursor_d

    outdoor, humidity = simulate_weather(index, config, rng["weather"], extra["heat_c"])
    occupancy = simulate_occupancy(index, config, rng["occupancy"], extra["occupancy"])
    true = normal_operation(outdoor, humidity, occupancy, effects, extra, config, rng["process"])
    clean = measure(true, bias, unsettled, config, rng["sensors"])
    clean.insert(0, "Timestamp", index)
    clean["Fault"] = fault

    raw, log = corrupt(clean, config, rng["corruption"])
    true.insert(0, "Timestamp", index)
    return {
        "raw": raw[COLUMNS], "clean_truth": clean[COLUMNS], "physics": true, "corruption_log": log,
        "fault_events": pd.DataFrame(episodes),
        "disturbances": pd.DataFrame(disturbances).sort_values("start").reset_index(drop=True),
        "row_scenarios": scenario_table(index, episodes, disturbances, hidden),
    }


def data_paths(version, out=ROOT / "data"):
    """Where one data version lives. Each version has its own folder and is never overwritten."""
    return Path(out) / "raw" / version / "hvac_raw.csv", Path(out) / "metadata" / version


def save(tables, config, seed, out):
    version = config["data_version"]
    raw_path, meta_dir = data_paths(version, out)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    content = tables["raw"].to_csv(index=False, date_format="%Y-%m-%d %H:%M", lineterminator="\n").encode()
    if raw_path.exists() and raw_path.read_bytes() != content:
        raise SystemExit(f"{raw_path} already holds different data. Raise data_version in the config instead.")
    raw_path.write_bytes(content)
    for name in ["fault_events", "disturbances", "row_scenarios", "corruption_log"]:
        tables[name].to_csv(meta_dir / f"{name}.csv", index=False, lineterminator="\n")
    summary = {"data_version": version, "seed": seed, "raw_rows": len(tables["raw"]),
               "rows_before_corruption": len(tables["clean_truth"]), "raw_sha256": hashlib.sha256(content).hexdigest()}
    (meta_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_config(path=ROOT / "config" / "generation_config.json"):
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "config" / "generation_config.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    cfg = load_config(args.config)
    used_seed = cfg["seed"] if args.seed is None else args.seed
    print(json.dumps(save(generate(cfg, used_seed), cfg, used_seed, args.out), indent=2))
