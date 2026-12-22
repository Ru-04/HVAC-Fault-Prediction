"""V5 simulator variant (additive: src/generate_data.py, src/generate_fleet.py and the V4 generator are imported, never edited).

Why this variant exists
    V4 changed the population (lead times, 15 % abrupt faults) and got a harder, differently composed benchmark: detection fell from
    .96 to .83 because abrupt faults cannot be detected before they happen, and cooling faults lost the long visible lead they had.
    V5 therefore keeps the original fault population (event schedule, lead-time distribution, type mix, severities, noise, missing data,
    disturbances, load variants A and B) and changes only how a degradation unfolds inside an event:

    1. Type-specific growth of the hidden health index. Wear accelerates (convex), fouling slows down (concave to linear), refrigerant loss is
       in between. The ranges are sub-ranges of the original 0.6-2.5, so no type gets a trajectory the original generator could not produce.
    2. Channel-specific progression. The original drives every sensor effect with the same scalar d(t). In real equipment the channels move in a
       typical order: bearing wear shows up in vibration (variability first) before efficiency drops; fouling lowers efficiency before capacity;
       a refrigerant leak lowers efficiency first and only later capacity, supply air and room temperature. Each channel follows
       severity * (d / severity) ** gamma with gamma < 1 for the leading channels and gamma > 1 for the lagging ones.
       The state at the fault is unchanged (d = severity gives the same effect size), so nothing is amplified at the failure; leading channels
       are larger early in the ramp, lagging channels smaller.
    3. Nothing else: no extra signal, no noise reduction, no time-to-fault information, same 11 raw columns.

Seeds are fixed here, before any model has seen the data. The generator is run once; the data is not regenerated after looking at results.

    python phase3/src/v5/gen_v5.py            (writes data/fleet_v5/<set>/variant_<A|B>/<chiller>/ ...)
"""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import generate_data as gd  # noqa: E402
import generate_fleet as gf  # noqa: E402

OUT = ROOT / "data" / "fleet_v5"

# growth exponent of the hidden health index d(t) = severity * (k / L) ** shape
SHAPE = {"mechanical": (1.0, 2.5), "heat_transfer": (0.6, 1.5), "cooling": (0.8, 2.0)}

# progression exponent of each effect channel relative to the health index (< 1 leads, > 1 lags)
CHANNEL_GAMMA = {
    "mechanical": {"vibration": (0.7, 1.0), "variability": (0.6, 0.9), "efficiency_loss": (1.2, 1.8),
                   "capacity_loss": (1.3, 2.0), "supply_temp": (1.4, 2.0), "indoor_temp": (1.0, 1.0)},
    "heat_transfer": {"vibration": (1.0, 1.0), "variability": (1.0, 1.0), "efficiency_loss": (0.7, 1.0),
                      "capacity_loss": (1.2, 1.8), "supply_temp": (1.2, 1.8), "indoor_temp": (1.5, 2.2)},
    "cooling": {"vibration": (1.0, 1.0), "variability": (1.0, 1.0), "efficiency_loss": (0.8, 1.1),
                "capacity_loss": (1.0, 1.4), "supply_temp": (1.3, 1.9), "indoor_temp": (1.5, 2.2)},
}

# set -> (master seed, chillers, schedule, chiller tag)
SETS = {
    "development": (9201, 24, "uniform", "V5D"),
    "validation": (9202, 12, "uniform", "V5V"),
    "holdout_regular": (9203, 12, "uniform", "V5R"),
    "holdout_irregular": (9204, 8, "irregular", "V5I"),
}


def simulate_fault_episodes_v5(index, config, rng):
    """Same lifecycle as generate_data.simulate_fault_episodes (ramp, fault, recovery, residual); only the ramp differs per type and channel."""
    n = len(index)
    settings = config["degradation"]
    effects = {key: np.zeros(n) for key in gd.EFFECTS}
    fault = np.zeros(n, dtype=int)
    hidden = np.zeros(n)
    unsettled = np.zeros(n)
    records, residuals = [], []

    for event in config["events"]:
        onset = index.get_loc(pd.Timestamp(event["onset"]))
        start = onset - event["degradation_days"] * gd.STEPS_PER_DAY
        end = onset + event["fault_hours"] * gd.STEPS_PER_HOUR
        coefficients = gd.FAULT_SCENARIOS[event["type"]](rng, config)
        severity = gd.uniform(rng, settings["severity"])
        shape = gd.uniform(rng, SHAPE[event["type"]])
        gamma = {key: gd.uniform(rng, CHANNEL_GAMMA[event["type"]][key]) for key in gd.EFFECTS}

        d = np.zeros(n)
        d[start:onset] = gd.degradation_profile(rng, onset - start, severity, shape)
        level = severity * gd.uniform(rng, settings["fault_boost"])
        d[onset:end] = level * (1 + gd.ar1(rng, end - onset, 0.9, 0.05))
        fault[onset:end] = 1

        recovery = int(rng.integers(*settings["recovery_hours"], endpoint=True)) * gd.STEPS_PER_HOUR
        residual = gd.uniform(rng, settings["residual"])
        recovery_shape = str(rng.choice(["exponential", "linear"]))
        x = np.arange(recovery) / recovery
        decay = np.exp(-4 * x) if recovery_shape == "exponential" else 1 - x
        d[end : end + recovery] = residual + (level - residual) * decay
        unsettled[end : end + recovery] = decay

        for key in gd.EFFECTS:
            channel = d.copy()
            ramp = np.clip(d[start:onset] / severity, 0, None)
            channel[start:onset] = severity * ramp ** gamma[key]
            effects[key] += coefficients[key] * channel
        hidden += d
        residuals.append((end + recovery, coefficients, residual, gd.uniform(rng, settings["vibration_baseline_shift"])))
        records.append({
            "event_id": event["id"], "type": event["type"],
            "degradation_start": index[start], "onset": index[onset], "fault_end": index[end],
            "recovery_end": index[end + recovery], "severity": round(severity, 3), "shape": round(shape, 3),
            "recovery_shape": recovery_shape, "residual": round(residual, 3),
            **{f"effect_{key}": round(value, 3) for key, value in coefficients.items()},
            **{f"gamma_{key}": round(value, 3) for key, value in gamma.items()},
        })

    # A repair is imperfect: the small residual lasts until the next maintenance visit.
    visit_ends = [index.get_loc(r["fault_end"]) for r in records] + [n]
    for i, (recovery_end, coefficients, residual, shift) in enumerate(residuals):
        until = visit_ends[i + 1]
        for key in gd.EFFECTS:
            effects[key][recovery_end:until] += coefficients[key] * residual
        effects["vibration"][recovery_end:until] += shift

    return effects, fault, hidden, unsettled, records


def patch():
    gd.simulate_fault_episodes = simulate_fault_episodes_v5
    gf.TAGS.update({name: tag for name, (_, _, _, tag) in SETS.items()})


def job(args):
    patch()
    return gf.generate_chiller(args)


def main():
    patch()
    jobs = []
    for name, (master, n, schedule, _) in SETS.items():
        jobs += [(name, i, v, 18, str(OUT), "standard", master, schedule) for v in ("A", "B") for i in range(n)]
    with ProcessPoolExecutor(3) as pool:
        infos = list(pool.map(job, jobs))
    source = Path(__file__).read_bytes()
    spec = {"generator": "phase3/src/v5/gen_v5.py", "generator_sha256": hashlib.sha256(source).hexdigest(),
            "shape": SHAPE, "channel_gamma": CHANNEL_GAMMA, "sets": {k: {"master_seed": v[0], "chillers": v[1], "schedule": v[2], "tag": v[3]} for k, v in SETS.items()}}
    (OUT / "generation_spec.json").write_text(json.dumps(spec, indent=1))
    for name, (master, n, schedule, _) in SETS.items():
        chillers = [i for i in infos if i["set"] == name]
        (OUT / name / "manifest.json").write_text(json.dumps({"set": name, "master_seed": master, "schedule": schedule,
                                                               "generator": "phase3/src/v5/gen_v5.py over src/generate_fleet.py", "chillers": chillers}, indent=1))
        a = [c for c in chillers if c["variant"] == "A"]
        print(name, "chillers", len(a), "fault events", sum(c["fault_events"] for c in a))


if __name__ == "__main__":
    main()
