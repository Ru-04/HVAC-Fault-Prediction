"""V5 data integrity and comparison with the original and V4 data. No model is involved.

    python phase3/src/v5/data_check.py     ->  phase3/outputs_v5/data_check/*.csv  and  data_check.json

Checks: raw columns, chiller and seed uniqueness across all non-sealed fleets, set sizes and event counts, fault-type mix, lead and shape distributions,
fault-state effect size by channel (must equal the original generator's range), and how much of each channel is present N days before the fault.
Hidden simulator metadata (degradation start, shape, channel exponents) is used here for diagnosis only; no model reads it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V5, V4, ORIG = ROOT / "data" / "fleet_v5", ROOT / "data" / "fleet_v4_precursor", ROOT / "data" / "fleet_v3"
OUT = ROOT / "phase3" / "outputs_v5" / "data_check"
RAW_COLUMNS = ["Timestamp", "Outdoor_Temp_C", "Indoor_Temp_C", "Humidity_%", "Chiller_Load_%", "Supply_Air_Temp_C", "Return_Air_Temp_C", "Power_kW", "COP", "Vibration_mm_s", "Fault"]
OPEN_ORIGINAL_SETS = ["development", "pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev"]    # sealed sets are never opened
CHANNELS = ["vibration", "variability", "efficiency_loss", "capacity_loss", "supply_temp", "indoor_temp"]


def events(root, variant="A"):
    frames = []
    for path in sorted((root / f"variant_{variant}").glob("*/metadata/fault_events.csv")):
        e = pd.read_csv(path, parse_dates=["degradation_start", "onset"])
        e["chiller"] = path.parents[1].name
        frames.append(e)
    e = pd.concat(frames)
    e["lead_days"] = (e.onset - e.degradation_start).dt.total_seconds() / 86400
    return e


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}

    # raw schema of every V5 file
    bad = []
    for path in V5.glob("*/variant_*/*/raw.csv.gz"):
        cols = list(pd.read_csv(path, nrows=1).columns)
        if cols != RAW_COLUMNS:
            bad.append(str(path.relative_to(ROOT)))
    report["raw_files"] = len(list(V5.glob("*/variant_*/*/raw.csv.gz")))
    report["raw_files_with_unexpected_columns"] = bad

    # seeds and chiller identifiers across everything that may be opened
    v5_seeds, other_seeds = {}, {}
    for st in (p.name for p in V5.iterdir() if p.is_dir()):
        for path in (V5 / st / "variant_A").glob("*/chiller.json"):
            v5_seeds[f"{st}/{path.parent.name}"] = json.loads(path.read_text())["seed"]
    for root, sets in ((V4, [p.name for p in V4.iterdir() if p.is_dir()]), (ORIG, OPEN_ORIGINAL_SETS)):
        for st in sets:
            for path in (root / st / "variant_A").glob("*/chiller.json"):
                other_seeds[f"{root.name}/{st}/{path.parent.name}"] = json.loads(path.read_text())["seed"]
    report["v5_chillers"] = len(v5_seeds)
    report["v5_seed_duplicates_within"] = len(v5_seeds) - len(set(v5_seeds.values()))
    report["v5_seed_collisions_with_original_or_v4"] = sorted(set(v5_seeds.values()) & set(other_seeds.values()))

    # counts, mix, leads, shapes
    E = {st: events(V5 / st) for st in sorted(p.name for p in V5.iterdir() if p.is_dir())}
    original = events(ORIG / "development")
    v4 = events(V4 / "development")
    counts = []
    for st, e in E.items():
        counts.append({"set": st, "chillers": e.chiller.nunique(), "events": len(e), **{f"n_{t}": int((e.type == t).sum()) for t in ("mechanical", "heat_transfer", "cooling")}})
    pd.DataFrame(counts).to_csv(OUT / "counts.csv", index=False)

    rows = []
    for label, e in (("original development", original), ("v4 development", v4), ("v5 development", E["development"]), ("v5 validation", E["validation"]),
                     ("v5 holdout_regular", E["holdout_regular"]), ("v5 holdout_irregular", E["holdout_irregular"])):
        for typ in ("all", "mechanical", "heat_transfer", "cooling"):
            s = e if typ == "all" else e[e.type == typ]
            rows.append({"data": label, "type": typ, "events": len(s), "lead_median": s.lead_days.median(), "lead_p10": s.lead_days.quantile(.1), "lead_p90": s.lead_days.quantile(.9),
                         "share_lead_lt7": (s.lead_days < 7).mean(), "share_lead_lt14": (s.lead_days < 14).mean(), "shape_median": s["shape"].median(), "severity_median": s.severity.median()})
    pd.DataFrame(rows).to_csv(OUT / "leads_shapes.csv", index=False)

    # hidden channel visibility: fraction of the final effect present L days before the fault
    vis = []
    dev = E["development"]
    for typ in ("mechanical", "heat_transfer", "cooling"):
        s = dev[dev.type == typ]
        for ch in CHANNELS:
            if s[f"effect_{ch}"].max() < 0.1:
                continue
            for L in (30, 21, 14, 7):
                ramp = np.clip(1 - L / s.lead_days, 0, 1)
                size = (s[f"effect_{ch}"] * s.severity * ramp ** (s["shape"] * s[f"gamma_{ch}"])).to_numpy()
                final = (s[f"effect_{ch}"] * s.severity).to_numpy()
                vis.append({"type": typ, "channel": ch, "days_before_fault": L, "events": len(s), "median_share_of_final_effect": float(np.median(size / final)),
                            "share_events_ge5pct": float((size / final >= .05).mean())})
    pd.DataFrame(vis).to_csv(OUT / "channel_visibility.csv", index=False)
    original_like = []
    for typ in ("mechanical", "heat_transfer", "cooling"):
        s = original[original.type == typ]
        for L in (30, 21, 14, 7):
            f = np.clip(1 - L / s.lead_days, 0, 1) ** s["shape"]
            original_like.append({"data": "original", "type": typ, "days_before_fault": L, "median_share_of_final_effect": float(f.median()), "share_events_ge5pct": float((f >= .05).mean())})
    pd.DataFrame(original_like).to_csv(OUT / "original_visibility.csv", index=False)

    # healthy sensor level comparison, development chillers, variant A (fault-free rows only)
    sens = [c for c in RAW_COLUMNS[1:-1]]
    def healthy_mean(root):
        parts = []
        for path in sorted((root / "development" / "variant_A").glob("*/raw.csv.gz")):
            d = pd.read_csv(path)
            parts.append(d.loc[d.Fault == 0, sens].mean())
        return pd.concat(parts, axis=1).mean(axis=1)
    cmp = pd.DataFrame({"original": healthy_mean(ORIG), "v5": healthy_mean(V5)}).assign(ratio=lambda x: x.v5 / x.original)
    cmp.to_csv(OUT / "healthy_sensor_means.csv")
    report["healthy_mean_ratio_range"] = [float(cmp.ratio.min()), float(cmp.ratio.max())]
    report["fault_state_effect_range_ok"] = bool(all(E["development"][f"effect_{c}"].between(0, 2.6).all() for c in CHANNELS))
    (OUT.parent / "data_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    v = pd.DataFrame(vis); print(v[v.days_before_fault == 14].round(2).to_string(index=False))
    print(pd.DataFrame(original_like).query("days_before_fault == 14").round(2).to_string(index=False))
    print(cmp.round(3).to_string())


if __name__ == "__main__":
    main()
