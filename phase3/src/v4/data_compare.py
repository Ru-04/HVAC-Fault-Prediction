"""Original vs experimental v4 DATA, before any model: how much of the hidden degradation is present L days before the fault (simulator metadata used for
diagnosis only), lead and shape distributions, event counts.   python phase3/src/v4/data_compare.py
->  phase3/outputs_v4/data_compare_{leads,visibility,counts}.csv"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "phase3" / "outputs_v4"; OUT.mkdir(parents=True, exist_ok=True)
SOURCES = {"original": [("development", ROOT / "data/fleet_v3/development"), ("irregular_dev", ROOT / "data/fleet_v3/irregular_dev")],
           "v4": [("development", ROOT / "data/fleet_v4_precursor/development"), ("holdout_irregular", ROOT / "data/fleet_v4_precursor/holdout_irregular"),
                  ("holdout_regular", ROOT / "data/fleet_v4_precursor/holdout_regular")]}
LEADS = (30, 21, 14, 7, 3)


def events(root, variant="A"):
    out = []
    for f in sorted((root / f"variant_{variant}").glob("*/metadata/fault_events.csv")):
        e = pd.read_csv(f, parse_dates=["degradation_start", "onset"]); e["chiller"] = f.parents[1].name; out.append(e)
    e = pd.concat(out); e["lead_days"] = (e.onset - e.degradation_start).dt.total_seconds() / 86400
    return e


def effect(e, L):   # fraction of the final degradation size present L days before onset (shape/lead as simulated)
    return np.clip(1 - L / e.lead_days, 0, 1) ** e["shape"]


def main():
    lead_rows, vis_rows, cnt = [], [], []
    for data, parts in SOURCES.items():
        for set_name, root in parts:
            e = events(root)
            cnt.append({"data": data, "set": set_name, "chillers": e.chiller.nunique(), "events": len(e), **{f"n_{t}": int((e.type == t).sum()) for t in ("mechanical", "heat_transfer", "cooling")}})
    E = {d: pd.concat([events(r).assign(set=s) for s, r in p if (r / "variant_A").exists()]) for d, p in SOURCES.items()}
    for d, e in E.items():
        e = e[e.set.isin(["development"])]                   # like for like: the 24 development chillers of each data version
        for typ in ["all", "mechanical", "heat_transfer", "cooling"]:
            s = e if typ == "all" else e[e.type == typ]
            row = {"data": d, "type": typ, "events": len(s), "lead_median": s.lead_days.median(), "lead_p10": s.lead_days.quantile(.1), "lead_p90": s.lead_days.quantile(.9),
                   "shape_median": s["shape"].median(), "share_lead_lt7": (s.lead_days < 7).mean(), "share_lead_lt14": (s.lead_days < 14).mean(), "share_lead_ge21": (s.lead_days >= 21).mean(),
                   "severity_median": s.severity.median()}
            lead_rows.append(row)
            for L in LEADS:
                f = effect(s, L)
                vis_rows.append({"data": d, "type": typ, "lead_days_before_fault": L, "events": len(s), "hidden_effect_ge5pct": (f >= .05).mean(), "hidden_effect_ge10pct": (f >= .10).mean(),
                                 "hidden_effect_median": f.median(), "hidden_effect_p25": f.quantile(.25)})
    pd.DataFrame(lead_rows).to_csv(OUT / "data_compare_leads.csv", index=False)
    pd.DataFrame(vis_rows).to_csv(OUT / "data_compare_visibility.csv", index=False)
    pd.DataFrame(cnt).to_csv(OUT / "data_compare_counts.csv", index=False)
    print(pd.DataFrame(cnt).to_string(index=False)); print(pd.DataFrame(lead_rows).round(2).to_string(index=False))
    v = pd.DataFrame(vis_rows); print(v[v.type == "all"].pivot(index="lead_days_before_fault", columns="data", values="hidden_effect_ge5pct").round(2).to_string())
    print(v[v.lead_days_before_fault == 14].pivot(index="type", columns="data", values="hidden_effect_ge5pct").round(2).to_string())


if __name__ == "__main__":
    main()
