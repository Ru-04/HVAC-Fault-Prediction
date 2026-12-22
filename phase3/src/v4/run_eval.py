"""Development out-of-fold evaluation with the benchmark's definitions, for the ORIGINAL data (reads only existing outputs) or the v4 data.
   python phase3/src/v4/run_eval.py original|v4 A|B     ->  phase3/outputs_v4/eval_{data}_{v}_{summary,events}.csv
Both alert rules: 14-day expiry (project rule) and 7-day expiry (adopted rule)."""
import sys
data, v = sys.argv[1], sys.argv[2]
if data == "v4":
    import env
else:
    import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/.."); import p3common  # noqa
import pandas as pd
from pathlib import Path
import p3common as C
import evalkit as K

ROOT = C.ROOT
SRC = ROOT / "data" / ("fleet_v4_precursor" if data == "v4" else "fleet_v3") / "development" / f"variant_{v}"
OUT = ROOT / "phase3" / "outputs_v4"; OUT.mkdir(exist_ok=True, parents=True)
events_of = lambda cid: pd.read_csv(SRC / cid / "metadata" / "fault_events.csv", parse_dates=["onset"])
rows, evs = [], []
for system, name in (("control (original RF)", "control__rf"), ("final (RF + degradation features)", "plus_degradation__rf")):
    for exp in (14, 7):
        d, ev, tot = K.dev_oof(v, name, events_of, expiry_days=exp)
        rows.append({"data": data, "variant": v, "system": system, "expiry_days": exp, "faults": int(d["events"]), "detected_share": d["detected_share"], "early7_share": d["early_share"],
                     "alert_precision": d["alert_precision"], "fa_per_chiller_month": d["fa_per_chiller_month"], "time_in_alert": d["share_time_in_alert"],
                     "early10_share": ev.lead_ge10.mean() if len(ev) else None, "alert_ge14d_before_share": ev.alert_30d_before_ge14.mean() if len(ev) else None,
                     "early7_share_from_events": ev.early7.mean()})
        evs.append(ev.assign(data=data, variant=v, system=system, expiry_days=exp))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / f"eval_{data}_{v}_summary.csv", index=False)
pd.concat(evs).to_csv(OUT / f"eval_{data}_{v}_events.csv", index=False)
