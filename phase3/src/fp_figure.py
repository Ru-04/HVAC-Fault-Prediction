"""Figure + compact tables for the fault-pattern analysis (reads outputs/patterns/*.csv).  python phase3/src/fp_figure.py"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import p3common as C

out = C.out_dir("patterns"); fig_dir = C.out_dir("report") / "figures"; fig_dir.mkdir(exist_ok=True, parents=True)
BINS = ["30-22", "21-15", "14-8", "7-1"]
ORDER = ["vib_level", "vib_variability", "efficiency_loss", "power_excess", "capacity_drop", "supply_warm", "indoor_warm", "dt_resid", "dt_raw"]
LABEL = {"vib_level": "vibration level", "vib_variability": "vibration variability", "efficiency_loss": "efficiency loss (COP)", "power_excess": "power excess",
         "capacity_drop": "capacity drop", "supply_warm": "supply air warmer", "indoor_warm": "indoor warmer", "dt_resid": "supply-return dT (load-adjusted)", "dt_raw": "supply-return dT (raw)"}
tabs = pd.concat([pd.read_csv(out / f"bins_{v}.csv") for v in "AB"])
fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=False)
for r, v in enumerate("AB"):
    for c, typ in enumerate(["all", "mechanical", "heat_transfer", "cooling"]):
        t = tabs[(tabs.variant == v) & (tabs.type == typ)].pivot_table(index="series", columns="bin_days_before", values="auc").reindex(index=ORDER, columns=BINS)
        ax = axes[r, c]
        im = ax.imshow(t.to_numpy(), cmap="Blues", vmin=.4, vmax=1.0, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{b} d" for b in BINS], fontsize=8)
        ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([LABEL[o] for o in ORDER] if c == 0 else [], fontsize=8)
        for i in range(len(ORDER)):
            for j in range(4):
                x = t.iloc[i, j]
                if x == x:
                    ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=7.5, color="white" if x > .75 else "#222")
        ax.set_title(f"variant {v}: {typ.replace('_', ' ')}", fontsize=10)
fig.suptitle("How well does each sensor signal separate the days before a fault from healthy days? (AUC; 0.5 = no information)", fontsize=11)
fig.colorbar(im, ax=axes, shrink=.6, label="AUC")
fig.savefig(fig_dir / "12_fault_patterns.png", dpi=130, bbox_inches="tight")
print("saved")
# compact tables
e = pd.concat([pd.read_csv(out / f"earliest_{v}.csv") for v in "AB"])
print(e[e.type != "all"].pivot_table(index=["type", "series"], columns="variant", values="earliest_bin_with_auc_ge_60_contiguous", aggfunc="first").to_string())
co = pd.concat([pd.read_csv(out / f"comovement_{v}.csv").assign(variant=v) for v in "AB"])
print(co.groupby(["variant", "type", "window"]).n_series_above_1sd.mean().unstack().round(2).to_string())
# chiller consistency
cons = tabs[(tabs.type != "all") & (tabs.bin_days_before.isin(["14-8", "7-1"]))].pivot_table(index=["variant", "type", "series"], columns="bin_days_before", values="chillers_with_median_above_q90")
print(cons.round(2).loc[(slice(None), slice(None), ["vib_level", "efficiency_loss", "supply_warm", "indoor_warm", "capacity_drop", "dt_resid"]), :].to_string())
