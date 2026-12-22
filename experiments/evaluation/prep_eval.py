"""X5: cleaning quality of P0..P4 against the corruption log (evaluation only) on the development chillers (variant A).
Writes outputs/exp/metrics/x5_cleaning_quality.csv and x5_degradation_signal.csv"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from phase2 import fleetio as fio, prep

SET = sys.argv[1] if len(sys.argv) > 1 else "development"; LIM = int(sys.argv[2]) if len(sys.argv) > 2 else 24
rows, sig = [], []
dirs = fio.chiller_dirs(SET, "A")[:LIM]
for d in dirs:
    raw = fio.load_raw(d); log = fio.meta(d, "corruption_log.csv"); rs = fio.meta(d, "row_scenarios.csv.gz").set_index("Timestamp")
    raw_g = raw.drop_duplicates("Timestamp").set_index("Timestamp")[prep.SENSORS]
    truth = raw_g.copy()
    cell = log[(log["column"] != "*") & log["issue"].isin(["frozen", "outlier", "invalid", "missing"])]
    for t, c, o in zip(cell["Timestamp"], cell["column"], cell["original_value"]):
        if t in truth.index: truth.at[t, c] = o
    for m in prep.METHODS:
        data, flags, _ = prep.clean(raw, m)
        rep = prep.cleaning_report(raw, log, data, flags)
        for issue, v in rep.items():
            rows.append({"chiller": d.name, "method": m, "issue": issue, **v})
        common = truth.index.intersection(data.index)
        err = (data.loc[common, prep.SENSORS] - truth.loc[common]).abs()
        phase = rs["phase"].reindex(common); scen = rs["scenario"].reindex(common)
        for s in ["Vibration_mm_s", "COP", "Supply_Air_Temp_C", "Power_kW"]:
            for name, mask in [("degradation", phase == "degradation"), ("healthy", (scen == "normal") & (phase == "healthy"))]:
                e = err.loc[mask.to_numpy(), s].dropna()
                sig.append({"chiller": d.name, "method": m, "sensor": s, "rows_kind": name, "mean_abs_error": float(e.mean()), "p99_abs_error": float(e.quantile(.99)), "n": len(e),
                            "truth_std": float(truth.loc[mask.to_numpy(), s].std())})
q = pd.DataFrame(rows)
agg = q.groupby(["method", "issue"])[[c for c in q.columns if c not in ("chiller", "method", "issue")]].sum(numeric_only=True).reset_index()
agg.to_csv(ROOT / f"outputs/exp/metrics/x5_cleaning_quality_{SET}.csv", index=False)
s = pd.DataFrame(sig); s.groupby(["method", "sensor", "rows_kind"])[["mean_abs_error", "p99_abs_error"]].mean().reset_index().to_csv(ROOT / f"outputs/exp/metrics/x5_degradation_signal_{SET}.csv", index=False)
pd.set_option("display.width", 200)
print(agg.to_string())
print(s.groupby(["method", "sensor", "rows_kind"])[["mean_abs_error"]].mean().unstack([1, 2]).round(4).to_string())
