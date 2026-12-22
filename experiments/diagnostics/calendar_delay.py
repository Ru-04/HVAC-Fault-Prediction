"""How much does the days-since-last-fault rule depend on timely maintenance records?  Development protocol-P units, 14-day horizon.
A record delay of D days means the rule learns about an active-fault row only D days after it happened.
   python experiments/diagnostics/calendar_delay.py  ->  outputs/exp/metrics/calendar_record_delay.csv"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import joblib, numpy as np, pandas as pd
from phase2 import fleet, alerts, metrics
from oof_analysis import OOF

def delayed(fault, days):
    """Days since the latest fault row that is already on record at each time (days since start if none)."""
    f = np.nan_to_num(fault).astype(int); idx = np.arange(len(f)); D = int(days * 96)
    last = np.maximum.accumulate(np.where(f == 1, idx, 0))
    known = np.r_[np.zeros(min(D, len(f)), int), last[:max(len(f) - D, 0)]]
    return ((idx - known) / 96.0).astype("float32")

rows = []
chillers = fleet.load_set("development", "A", "P0")
for D in (0, 1, 3, 7, 14, 30):
    units, meta_all, sc_all = [], [], []
    for k in range(4):
        held = fleet.groups(sorted(chillers))[k]; cut = pd.Timestamp(fleet.CUTS[k])
        meta = joblib.load(OOF / "development/A/P0" / f"valmeta_fold{k}.joblib")
        for m, c in zip(meta, held):
            d = chillers[c]["data"]; start = int(np.searchsorted(d.index, cut))
            assert m["cid"] == c
            s = delayed(d["Fault"].to_numpy(dtype=float), D)[start:]
            units.append(alerts.make_unit(k, c, s, m["fault"], m["onsets"][14], np.nan_to_num(m["label"][14]), m["scored"][14], 14)); meta_all.append(m); sc_all.append(s)
    v = np.concatenate([u["score"]["none"][u["scored"]] for u in units])
    cl = alerts.combos({sm: np.unique(np.quantile(v, np.linspace(.5, .999, 30))) for sm in ("none",)})
    stats = alerts.compute_stats(units, cl); f1 = alerts.f1_table(units, cl); fold = np.array([u["fold"] for u in units])
    tot = np.zeros((len(units), len(alerts.STAT)))
    for k in range(4):
        j = alerts.select(stats, cl, f1, fold != k, 0.5); tot[fold == k] = stats[j][fold == k]
    y, s, _ = metrics.pooled(meta_all, sc_all, 14); r = metrics.row_summary(y, s); e = alerts.summarize(tot, np.ones(len(units), bool))
    rows.append({"record_delay_days": D, "ap": r["ap"], "lift": r["lift"], "early_share": e["early_share"], "fa_per_chiller_month": e["fa_per_chiller_month"]})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "outputs/exp/metrics/calendar_record_delay.csv", index=False)
