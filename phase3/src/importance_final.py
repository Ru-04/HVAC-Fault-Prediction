"""Feature importance of the final Random Forests (impurity importance of the fitted models in phase3/models; development chillers only).
   python phase3/src/importance_final.py  ->  phase3/outputs/report/importance_final.csv, figures/06_importance.png"""
import sys
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import p3common as C

SIGNAL = [("vibration", ("vib",)), ("efficiency / COP", ("cop", "efficiency", "output_per_load_mean", "power_per_load")), ("supply air temperature", ("supply",)),
          ("indoor temperature", ("indoor",)), ("capacity / cooling dT", ("capacity", "cooling_dt")), ("power", ("power",)), ("agreement of several signals", ("d_top3", "d_largest", "d_signals_above"))]


def signal_of(col):
    for name, keys in SIGNAL[::-1][:1] + SIGNAL[:-1]:
        if any(k in col for k in keys):
            return name
    return "load / weather / calendar / other"


rows = []
for v in "AB":
    m = joblib.load(C.ROOT / "phase3" / "models" / f"final_rf_{v}.joblib")
    rf = m["model"].model
    imp = pd.Series(rf.feature_importances_, index=m["columns"])
    for c, x in imp.items():
        rows.append({"variant": v, "feature": c, "importance": x, "group": "degradation (d_)" if c.startswith("d_") else "Phase 2 historical", "signal": signal_of(c)})
t = pd.DataFrame(rows); t.to_csv(C.out_dir("report") / "importance_final.csv", index=False)
print(t.groupby(["variant", "group"]).importance.sum().round(3).to_string())
sig = t.groupby(["variant", "signal"]).importance.sum().unstack(0).round(3).sort_values("A", ascending=False); print(sig.to_string())
top = t.groupby("feature").importance.mean().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
ax[0].barh(range(len(top)), top.to_numpy()[::-1], color="#2a6fb0"); ax[0].set_yticks(range(len(top)), top.index[::-1], fontsize=8); ax[0].set_title("Top 15 features (mean of variants A and B)", fontsize=10)
ax[0].set_xlabel("impurity importance")
s = sig.mean(axis=1).sort_values()
ax[1].barh(range(len(s)), s.to_numpy(), color="#2a6fb0"); ax[1].set_yticks(range(len(s)), s.index, fontsize=8); ax[1].set_title("Importance summed by signal", fontsize=10); ax[1].set_xlabel("share of total importance")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(C.out_dir("report") / "figures" / "06_importance.png", dpi=130)
print(top.round(3).to_string())
