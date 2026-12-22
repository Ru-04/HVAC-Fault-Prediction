"""Simple monitoring rules (higher = more risk) on a cleaned chiller frame. Raw rules mirror src/modeling.baseline_scores;
'z' rules normalise by the chiller's own commissioning window (median / robust sigma of the 24 h mean); calendar = days since last fault."""
import numpy as np, pandas as pd
CAL = 30 * 96

def rule_scores(data):
    mean = lambda s: s.rolling(96, min_periods=48).mean()
    opl = data["COP"] * data["Power_kW"] / data["Chiller_Load_%"].clip(lower=1)
    raw = {"vibration": mean(data["Vibration_mm_s"]), "COP": -mean(data["COP"]), "supply_temp": mean(data["Supply_Air_Temp_C"]),
           "output_per_load": -mean(opl)}
    out = dict(raw)
    for k, s in raw.items():
        c = s.iloc[CAL // 2:CAL].dropna(); sig = max(1.4826 * float(np.median(np.abs(c - np.median(c)))), 1e-6)
        out[k + "_z"] = (s - float(np.median(c))) / sig
    f = np.nan_to_num(data["Fault"].to_numpy(dtype=float)).astype(int); idx = np.arange(len(f))
    last = np.maximum.accumulate(np.where(f == 1, idx, 0))      # before the first fault: days since start
    out["calendar"] = pd.Series((idx - last) / 96.0, index=data.index)
    return {k: v.to_numpy(dtype="float32") for k, v in out.items()}
