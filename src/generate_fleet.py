"""Multi-chiller synthetic fleet (Phase 2). Additive: reuses src/generate_data.py unchanged.

Every chiller is an independent simulation (own seed, own equipment parameters, own randomised fault schedule) produced by
calling `generate_data.generate` with a per-chiller copy of config/generation_config.json. Ranges: experiments/configs/fleet_ranges.json
(EXPERIMENTAL assumptions, not manufacturer data).

Load definitions (two separately versioned variants, same physical series, same seeds):
  A  reported load = delivered cooling / AVAILABLE capacity (original generator; saturates at 100 %). Power*COP/Load = available capacity.
  B  reported load = delivered cooling / RATED capacity. Power*COP/Load = rated capacity (a per-chiller constant): no capacity shortcut.
The internal operating fraction used for COP and vibration is unchanged in both variants.

    python src/generate_fleet.py --set pilot --n 6 --months 12 --out data/fleet_v3
"""
import argparse, copy, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data as gd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RANGES = json.loads((ROOT / "experiments" / "configs" / "fleet_ranges.json").read_text())
R = RANGES["ranges"]
SET_MASTER = {"pilot": "master_pilot", "development": "master_development", "final_test": "master_final_test",
              "stress": "master_stress", "memoryless": "master_memoryless", "irregular_dev": "master_irregular_dev",
              "final_test_irregular": "master_final_irregular", "rep1": "master_rep1", "rep2": "master_rep2", "rep3": "master_rep3"}
TYPES = ["mechanical", "heat_transfer", "cooling"]


def chiller_seed(master, i):
    return int(np.random.SeedSequence(master).spawn(i + 1)[i].generate_state(1)[0])


def draw_params(rng, condition):
    """Equipment and environment of one chiller (all from fleet_ranges.json)."""
    u = lambda b: float(rng.uniform(*b))
    stress = condition == "stress"
    sev_lo, sev_hi = (u((0.4, 0.5)), u((0.55, 0.65))) if stress else (u((0.4, 0.75)), u((0.8, 1.0)))
    profile = str(rng.choice(list(R["occupancy_profiles"]["values"])))
    factor = (lambda: u((1.6, 2.2))) if stress else (lambda: u(R["sensor_noise_factor"]["range"]))
    return {
        "rated_capacity_kw": round(u(R["rated_capacity_kw"]["range"])), "cop_reference": round(u(R["cop_reference"]["range"]), 3),
        "efficiency_offset": round(u(R["efficiency_offset"]["range"]), 4),
        "baseline_vibration_offset": round(u(R["baseline_vibration_offset_mm_s"]["range"]), 3),
        "weather_offset_c": round(u((3.0, 6.0)) if stress else u(R["weather_offset_c"]["range"]), 2),
        "occupancy_profile": profile, "severity": [round(sev_lo, 3), round(sev_hi, 3)],
        "shape": [0.6, 2.5], "recovery_hours": [int(u(R["recovery_hours"]["lo"])), int(u(R["recovery_hours"]["hi"]))],
        "residual_scale": round(u(R["residual_scale"]["range"]), 3),
        "noise_factor": {s: round(factor(), 3) for s in gd.SENSORS}, "bias_factor": round(factor(), 3),
        "corruption_factor": 2.0 if stress else 1.0,
    }


def onset_gap(rng, schedule):
    """Days from one fault onset to the next."""
    if schedule == "uniform": return float(rng.uniform(*R["fault_onset_gap_days"]["range"]))
    if schedule == "memoryless": return float(np.clip(20 + rng.exponential(30), 20, 120))       # 20 d + Exp(30 d)
    if schedule == "irregular":
        c = RANGES["irregular_schedule"]
        return float(min(c["floor_days"] + rng.lognormal(np.log(c["median_extra_days"]), c["sigma"]), c["cap_days"]))
    raise ValueError(schedule)


def make_events(rng, start, n_days, params, tag, schedule="uniform"):
    """Randomised, non-overlapping fault lifecycles. Onsets are hour-aligned; types are drawn in shuffled blocks of three."""
    lo_d, hi_d = R["degradation_days"]["range"]
    f_lo, f_hi = R["fault_hours"]["range"]
    rec_hi = params["recovery_hours"][1]
    events, types = [], []
    d = int(rng.integers(lo_d, hi_d + 1))
    t = d + 8 + float(rng.uniform(0, 40))
    while t <= n_days - 8:
        fh = int(rng.integers(f_lo, f_hi + 1))
        if not types:
            types = list(rng.permutation(TYPES))
        onset = start + pd.Timedelta(hours=int(round(t * 24)))
        events.append({"id": f"{tag}-E{len(events) + 1:02d}", "type": str(types.pop()), "onset": onset.strftime("%Y-%m-%d %H:%M"),
                       "degradation_days": d, "fault_hours": fh})
        free_from = t + (fh + rec_hi) / 24 + 2
        gap = onset_gap(rng, schedule)
        t_next = t + gap
        d_next = int(rng.integers(lo_d, hi_d + 1))
        if t_next - d_next < free_from:                      # keep lifecycles from overlapping
            d_next = int(np.floor(t_next - free_from))
            if d_next < lo_d:
                d_next, t_next = lo_d, free_from + lo_d
        t, d = t_next, d_next
    return events


def build_config(base, params, events, start, end, seed, tag, set_name, n_days):
    c = copy.deepcopy(base)
    c["data_version"] = f"fleet_v3_{set_name}"
    c["seed"] = seed
    c["period"] = {"start": start.strftime("%Y-%m-%d %H:%M"), "end": end.strftime("%Y-%m-%d %H:%M"), "freq": "15min"}
    third = (end.normalize() + pd.Timedelta(days=1) - start.normalize()) / 3
    cuts = [start.normalize() + third * i for i in range(4)]
    c["splits"] = {"train": [cuts[0].strftime("%Y-%m-%d"), cuts[1].strftime("%Y-%m-%d")],     # placement thirds only
                   "val": [cuts[1].strftime("%Y-%m-%d"), cuts[2].strftime("%Y-%m-%d")],
                   "test": [cuts[2].strftime("%Y-%m-%d"), (end.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")]}
    ch = c["chiller"]
    ch["rated_capacity_kw"] = float(params["rated_capacity_kw"])
    ch["cop"]["reference"] = round(params["cop_reference"] * (1 + params["efficiency_offset"]), 4)
    ch["vibration"]["base"] = round(ch["vibration"]["base"] + params["baseline_vibration_offset"], 4)
    c["weather"]["mean_c"] = c["weather"]["mean_c"] + params["weather_offset_c"]
    c["occupancy"] = copy.deepcopy(R["occupancy_profiles"]["values"][params["occupancy_profile"]])
    for s, f in params["noise_factor"].items():
        spec = c["sensors"][s]
        k = "noise_fraction" if "noise_fraction" in spec else "noise_sigma"
        spec[k] = round(spec[k] * f, 5)
    for s, b in c["sensor_bias_size"].items():
        c["sensor_bias_size"][s] = [round(b[0] * params["bias_factor"], 4), round(b[1] * params["bias_factor"], 4)]
    c["degradation"]["severity"] = params["severity"]
    c["degradation"]["shape"] = params["shape"]
    c["degradation"]["recovery_hours"] = params["recovery_hours"]
    c["degradation"]["residual"] = [0.0, round(0.08 * params["residual_scale"], 4)]
    c["events"] = events
    scale = n_days / 546.0                                   # disturbance/corruption counts defined for 18 months
    for name, spec in c["disturbances"].items():
        spec["count"] = max(3, int(round(spec["count"] * scale))) if name != "false_precursor" else max(3, spec["count"] * n_days // 546)
    cor, k = c["corruption"], params["corruption_factor"]
    for key in ["invalid_count", "outlier_count", "duplicate_count"]:
        cor[key] = max(3, int(round(cor[key] * scale * k)))
    cor["missing_fraction"] = cor["missing_fraction"] * k
    cor["missing_blocks"]["count"] = max(3, int(round(cor["missing_blocks"]["count"] * scale * k)))
    cor["frozen"]["count"] = max(3, int(round(cor["frozen"]["count"] * scale * k)))
    return c


def load_variant_wrapper(original, rated):
    """Variant B: reported load relative to RATED capacity. All other columns are computed by `original` unchanged."""
    def wrapped(*a, **kw):
        t = original(*a, **kw)
        t["Chiller_Load_%"] = 100 * t["cooling_kw"] / rated
        return t
    return wrapped


TAGS = {"irregular_dev": "IRD", "final_test_irregular": "FIR", "rep1": "RPA", "rep2": "RPB", "rep3": "RPC"}   # earlier sets keep set_name[:3]


def generate_chiller(job):
    set_name, i, variant, months, out, condition, master = job[:7]
    schedule = job[7] if len(job) > 7 else "uniform"
    tag = f"{TAGS.get(set_name, set_name[:3].upper())}{i + 1:02d}"
    seed = chiller_seed(master, i)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 99]))        # parameters/schedule stream, independent of the simulator
    start = pd.Timestamp("2026-01-01 00:00")
    end = (start + pd.DateOffset(months=months)) - pd.Timedelta(minutes=15)
    n_days = (end - start).days + 1
    base = gd.load_config()
    params = draw_params(rng, condition)
    for attempt in range(20):                                                # a schedule may leave no free window for a hard scenario
        events = make_events(rng, start, n_days, params, tag, schedule)
        cfg = build_config(base, params, events, start, end, seed, tag, set_name, n_days)
        original = gd.normal_operation
        if variant == "B":
            gd.normal_operation = load_variant_wrapper(original, cfg["chiller"]["rated_capacity_kw"])
        try:
            t0 = time.perf_counter()
            tables = gd.generate(cfg, seed)
            break
        except ValueError as e:
            last = str(e)
        finally:
            gd.normal_operation = original
    else:
        raise RuntimeError(f"{tag}: no valid schedule after 20 attempts: {last}")
    folder = Path(out) / set_name / f"variant_{variant}" / tag
    folder.mkdir(parents=True, exist_ok=True)
    tables["raw"].to_csv(folder / "raw.csv.gz", index=False, date_format="%Y-%m-%d %H:%M", lineterminator="\n",
                         compression={"method": "gzip", "mtime": 0})
    meta = folder / "metadata"
    meta.mkdir(exist_ok=True)
    for name in ["fault_events", "disturbances", "corruption_log"]:
        tables[name].to_csv(meta / f"{name}.csv", index=False, lineterminator="\n")
    tables["row_scenarios"].to_csv(meta / "row_scenarios.csv.gz", index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    tables["physics"].to_csv(meta / "physics_truth.csv.gz", index=False, lineterminator="\n", float_format="%.5g", compression={"method": "gzip", "mtime": 0})
    cfg_text = json.dumps(cfg, sort_keys=True)
    info = {"chiller_id": tag, "set": set_name, "variant": variant, "seed": seed, "condition": condition, "months": months,
            "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(), "params": params,
            "rows_raw": len(tables["raw"]), "rows_before_corruption": len(tables["clean_truth"]),
            "fault_events": len(tables["fault_events"]),
            "fault_types": tables["fault_events"]["type"].value_counts().to_dict(),
            "raw_sha256": hashlib.sha256((folder / "raw.csv.gz").read_bytes()).hexdigest(),
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.perf_counter() - t0, 1), "attempts": attempt + 1, "schedule": schedule}
    (folder / "chiller.json").write_text(json.dumps(info, indent=1))
    (folder / "config.json").write_text(json.dumps(cfg, indent=1))
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=list(SET_MASTER))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--months", type=int, default=18)
    p.add_argument("--variants", nargs="+", default=["A", "B"])
    p.add_argument("--condition", default="standard")
    p.add_argument("--schedule", default="uniform", choices=["uniform", "memoryless", "irregular"])
    p.add_argument("--out", default=str(ROOT / "data" / "fleet_v3"))
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    master = RANGES["seeds"][SET_MASTER[a.set]]
    seals = {"final_test": "final_seal.json", "final_test_irregular": "final_seal_irregular.json"}
    if a.set in seals and (ROOT / "experiments" / "registry" / seals[a.set]).exists():
        sys.exit(f"refusing: {a.set} is already generated and sealed")
    if a.set in ("irregular_dev", "final_test_irregular") and a.schedule != "irregular":
        sys.exit(f"{a.set} must be generated with --schedule irregular")
    jobs = [(a.set, i, v, a.months, a.out, a.condition, master, a.schedule) for v in a.variants for i in range(a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        infos = list(ex.map(generate_chiller, jobs))
    manifest = {"set": a.set, "master_seed": master, "months": a.months, "condition": a.condition,
                "generator": "src/generate_fleet.py over src/generate_data.py", "chillers": infos,
                "total_rows": sum(i["rows_raw"] for i in infos if i["variant"] == a.variants[0]),
                "total_fault_events": sum(i["fault_events"] for i in infos if i["variant"] == a.variants[0])}
    path = Path(a.out) / a.set / "manifest.json"
    path.write_text(json.dumps(manifest, indent=1))
    print(a.set, "chillers", a.n, "rows/variant", manifest["total_rows"], "events", manifest["total_fault_events"],
          "max s/chiller", max(i["seconds"] for i in infos))


if __name__ == "__main__":
    main()
