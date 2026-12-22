"""Tables comparing original and v4 results with identical definitions. Joins the simulator's hidden degradation lead to each scored fault event (diagnosis only).
   python phase3/src/v4/report_tables.py  ->  phase3/outputs_v4/report_*.csv"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / "phase3" / "outputs_v4"
SRC = {"original": {"development": ROOT / "data/fleet_v3/development"}, "v4": {"development": ROOT / "data/fleet_v4_precursor/development",
       "holdout_regular": ROOT / "data/fleet_v4_precursor/holdout_regular", "holdout_irregular": ROOT / "data/fleet_v4_precursor/holdout_irregular"}}
rng = np.random.default_rng(0)


def with_lead(ev, data, v, default_set="development"):
    ev = ev.copy()
    if "set" not in ev: ev["set"] = default_set
    out = []
    for (st, cid, system, exp), g in ev.groupby(["set", "chiller", "system", "expiry_days"], sort=False):
        meta = pd.read_csv(SRC[data][st] / f"variant_{v}" / cid.split(":")[-1] / "metadata" / "fault_events.csv", parse_dates=["onset", "degradation_start"]).sort_values("onset")
        lead = ((meta.onset - meta.degradation_start).dt.total_seconds() / 86400).to_numpy()[len(meta) - len(g):]
        out.append(g.assign(hidden_lead=lead))
    return pd.concat(out)


def boot(g, col, n=1000):
    """95% interval over chillers (resampled with replacement)."""
    per = {c: x.to_numpy(float) for c, x in g.groupby("chiller")[col]}
    keys = list(per); s_ = np.array([per[c].sum() for c in keys]); n_ = np.array([len(per[c]) for c in keys])
    pick = rng.integers(0, len(keys), (n, len(keys)))
    v = s_[pick].sum(1) / n_[pick].sum(1)
    return np.percentile(v, [2.5, 97.5])


def main():
    allev = []
    for data in ("original", "v4"):
        for v in "AB":
            e = pd.read_csv(OUT / f"eval_{data}_{v}_events.csv"); e["set"] = "development"; e["group"] = "development (regular)"
            allev.append(with_lead(e, data, v).assign(split="development OOF", data=data))
    for v in "AB":
        h = pd.read_csv(OUT / f"holdout_{v}_events.csv") if (OUT / f"holdout_{v}_events.csv").exists() else None
        if h is not None: h["chiller"] = h["chiller"].str.split(":").str[-1]
        if h is not None: allev.append(with_lead(h, "v4", v).assign(split="v4 holdout", data="v4"))
    E = pd.concat(allev, ignore_index=True).reset_index(drop=True)
    E["lead_class"] = pd.cut(E.hidden_lead, [0, 8, 14, 1000], labels=["abrupt (<8 d)", "8-14 d", "gradual (>=14 d)"], right=False)
    E.to_csv(OUT / "report_events_all.csv", index=False)
    sys_final = E.system.str.startswith("final")
    rows = []
    for (data, split, v, system, exp), g in E.groupby(["data", "split", "variant", "system", "expiry_days"]):
        for by, key in (("all", None), ("type", "type"), ("lead_class", "lead_class"), ("schedule", "group")):
            for k, h in ([("all", g)] if key is None else g.groupby(key, observed=True)):
                if key == "group" and data == "original": continue
                h = h.reset_index(drop=True)
                lo, hi = boot(h, "early7") if len(h) > 5 else (np.nan, np.nan)
                rows.append({"data": data, "split": split, "variant": v, "system": system, "expiry_days": exp, "by": by, "group": str(k), "events": len(h),
                             "detected": h.detected.mean(), "early7": h.early7.mean(), "early7_lo": lo, "early7_hi": hi, "early10": h.lead_ge10.mean(), "alert_ge14d_before": h.alert_30d_before_ge14.mean()})
    R = pd.DataFrame(rows); R.to_csv(OUT / "report_event_breakdown.csv", index=False)
    pd.set_option("display.width", 220)
    f = R[(R.system.str.startswith("final")) & (R.expiry_days == 7) & (R.split == "development OOF")]
    print(f[f.by.isin(["all", "lead_class"])].pivot_table(index=["variant", "by", "group"], columns="data", values=["events", "detected", "early7"]).round(2).to_string())
    h = R[(R.split == "v4 holdout") & (R.expiry_days == 7)]
    print(h[["variant", "system", "by", "group", "events", "detected", "early7", "early7_lo", "early7_hi", "early10"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
