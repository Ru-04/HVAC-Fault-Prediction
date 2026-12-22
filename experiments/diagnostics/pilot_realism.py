"""X3: realism / integrity checks of a generated fleet set (default: pilot) + figures. Writes outputs/exp/metrics/x3_<set>_*.{json,csv}
and outputs/exp/figures/x3_<set>_*.png.   python experiments/diagnostics/pilot_realism.py [set]"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from phase2 import fleetio as fio
from evaluation import onset_positions, future_onset_label

SET = sys.argv[1] if len(sys.argv) > 1 else "pilot"
MET, FIG = ROOT / "outputs/exp/metrics", ROOT / "outputs/exp/figures"
MET.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
PAL = ["#2a6f97", "#d1495b", "#edae49", "#00798c", "#66a182", "#8d6a9f", "#555555", "#c97b3d"]
checks, rows, ev_all, cor_all = {}, [], [], []
dirsA, dirsB = fio.chiller_dirs(SET, "A"), fio.chiller_dirs(SET, "B")
tmp = {}
for dA, dB in zip(dirsA, dirsB):
    cid = dA.name; info = fio.info(dA)
    ph = pd.read_csv(dA / "metadata" / "physics_truth.csv.gz", parse_dates=["Timestamp"]).set_index("Timestamp")
    raw = fio.load_raw(dA); rawB = fio.load_raw(dB)
    ev = fio.meta(dA, "fault_events.csv"); ev["chiller"] = cid; ev["degradation_days"] = (ev.onset - ev.degradation_start).dt.total_seconds() / 86400
    ev_all.append(ev)
    cl = fio.meta(dA, "corruption_log.csv"); cl["chiller"] = cid; cor_all.append(cl)
    rs = fio.meta(dA, "row_scenarios.csv.gz")
    cap_rel = (ph["cooling_kw"] / ph["capacity_kw"]).max()
    rows.append(dict(chiller=cid, seed=info["seed"], rated_kw=info["params"]["rated_capacity_kw"], cop_ref=info["params"]["cop_reference"], profile=info["params"]["occupancy_profile"],
                     power_cop_identity_max_rel_err=float((ph["Power_kW"] * ph["COP"] / ph["cooling_kw"] - 1).abs().max()),
                     cooling_over_capacity_max=float(cap_rel), load_min=ph["Chiller_Load_%"].min(), load_max=ph["Chiller_Load_%"].max(),
                     cop_min=ph["COP"].min(), cop_max=ph["COP"].max(), power_min=ph["Power_kW"].min(), vib_min=ph["Vibration_mm_s"].min(),
                     supply_min=ph["Supply_Air_Temp_C"].min(), supply_max=ph["Supply_Air_Temp_C"].max(), indoor_min=ph["Indoor_Temp_C"].min(), indoor_max=ph["Indoor_Temp_C"].max(),
                     mean_load=ph["Chiller_Load_%"].mean(), mean_cop=ph["COP"].mean(), mean_power=ph["Power_kW"].mean(), mean_vib=ph["Vibration_mm_s"].mean(), mean_outdoor=ph["Outdoor_Temp_C"].mean(),
                     lag1_load=ph["Chiller_Load_%"].autocorr(1), lag96_load=ph["Chiller_Load_%"].autocorr(96), lag1_outdoor=ph["Outdoor_Temp_C"].autocorr(1),
                     corr_load_power=ph["Chiller_Load_%"].corr(ph["Power_kW"]), corr_load_vibration=ph["Chiller_Load_%"].corr(ph["Vibration_mm_s"]),
                     rows_raw=len(raw), fault_rows=int(raw["Fault"].sum()), events=len(ev)))
    # lifecycle overlap check
    ev = ev.sort_values("onset"); rows[-1]["lifecycle_overlaps"] = int((ev.degradation_start.iloc[1:].to_numpy() < ev.recovery_end.iloc[:-1].to_numpy()).sum())
    rows[-1]["min_onset_gap_days"] = float(ev.onset.diff().dt.total_seconds().min() / 86400) if len(ev) > 1 else np.nan
    # shortcut: output_per_load in variants A vs B vs true capacity
    for tag, rr in [("A", raw), ("B", rawB)]:
        r = rr.drop_duplicates("Timestamp").set_index("Timestamp").reindex(ph.index)
        ok = (r["Chiller_Load_%"] > 20) & r["Power_kW"].between(1, 5000) & r["COP"].between(0.5, 12) & r["Chiller_Load_%"].between(0, 100)
        opl = (r["Power_kW"] * r["COP"] / r["Chiller_Load_%"])[ok]
        rows[-1][f"corr_output_per_load_vs_true_capacity_{tag}"] = float(np.corrcoef(opl, ph["capacity_kw"][ok])[0, 1]) if opl.std() > 0 else np.nan
        rows[-1][f"cv_output_per_load_{tag}"] = float(opl.std() / opl.mean())
        tmp[(cid, tag)] = (r, ok)
    # 14-day label and single-signal separability (noise-free true physics, 24 h trailing means): optimistic upper bound
    fa = ph.index.isin(raw["Timestamp"]) & False
    fault = raw.drop_duplicates("Timestamp").set_index("Timestamp")["Fault"].reindex(ph.index).fillna(0).astype(int).to_numpy()
    lab = future_onset_label(len(ph), onset_positions(fault)).astype(float)
    ok = (fault == 0) & (np.arange(len(ph)) > 30 * 96) & (np.arange(len(ph)) < len(ph) - 14 * 96)
    sig = {"vibration": ph["Vibration_mm_s"], "cop": -ph["COP"], "supply_temp": ph["Supply_Air_Temp_C"], "power_per_load": ph["Power_kW"] / ph["Chiller_Load_%"].clip(lower=5),
           "output_per_load_A": -(ph["cooling_kw"] / (ph["cooling_kw"] / ph["capacity_kw"]).clip(lower=0.05))}
    for k, s in sig.items():
        m = s.rolling(96, min_periods=48).mean().to_numpy()
        good = ok & ~np.isnan(m)
        rows[-1][f"auc_{k}_24h"] = float(roc_auc_score(lab[good], m[good])) if 0 < lab[good].sum() < good.sum() else np.nan
    # overlap of harmless dips and genuine degradation
    dist = fio.meta(dA, "disturbances.csv")
    rows[-1]["n_dips_eff"] = int((dist.kind == "efficiency_dip").sum()); rows[-1]["n_dips_cap"] = int((dist.kind == "capacity_dip").sum())
    hid = rs.set_index("Timestamp")["hidden_degradation"]
    for e in ev.itertuples():
        seg = hid[(hid.index >= e.degradation_start) & (hid.index < e.onset)]
        eff = e.effect_efficiency_loss * seg
        ev_all[-1].loc[ev_all[-1].event_id == e.event_id, "deg_rows_eff_loss_in_dip_range"] = float(((eff >= 0.04) & (eff <= 0.14)).mean())
        ev_all[-1].loc[ev_all[-1].event_id == e.event_id, "deg_rows_eff_loss_below_dip_range"] = float((eff < 0.04).mean())
R = pd.DataFrame(rows); R.to_csv(MET / f"x3_{SET}_chiller_checks.csv", index=False)
EV = pd.concat(ev_all); EV.to_csv(MET / f"x3_{SET}_events.csv", index=False)
COR = pd.concat(cor_all); COR.groupby(["chiller", "issue"]).size().unstack(fill_value=0).to_csv(MET / f"x3_{SET}_corruption_counts.csv")
# cross-chiller independence: anomalies of daily mean outdoor temperature
daily = pd.DataFrame({fio.info(d)["chiller_id"]: pd.read_csv(d / "metadata/physics_truth.csv.gz", parse_dates=["Timestamp"]).set_index("Timestamp")["Outdoor_Temp_C"].resample("D").mean() for d in dirsA})
anom = daily - daily.rolling(30, center=True, min_periods=10).mean()
cm = anom.corr().to_numpy(); off = cm[~np.eye(len(cm), dtype=bool)]
S = {"set": SET, "chillers": len(dirsA), "events": int(len(EV)), "types": EV["type"].value_counts().to_dict(), "unique_seeds": R.seed.nunique() == len(R),
     "max_abs_outdoor_anomaly_corr_between_chillers": float(np.abs(off).max()), "mean_abs_outdoor_anomaly_corr": float(np.abs(off).mean()),
     "power_cop_identity_max_rel_err": float(R.power_cop_identity_max_rel_err.max()), "cooling_over_capacity_max": float(R.cooling_over_capacity_max.max()),
     "lifecycle_overlaps": int(R.lifecycle_overlaps.sum()), "min_onset_gap_days": float(R.min_onset_gap_days.min()),
     "load_range": [float(R.load_min.min()), float(R.load_max.max())], "cop_range": [float(R.cop_min.min()), float(R.cop_max.max())],
     "supply_range": [float(R.supply_min.min()), float(R.supply_max.max())], "indoor_range": [float(R.indoor_min.min()), float(R.indoor_max.max())],
     "max_single_signal_auc_24h_truth": {c[4:-4]: float(R[c].max()) for c in R.columns if c.startswith("auc_")},
     "output_per_load": {"corr_with_true_capacity_variant_A_mean": float(R.corr_output_per_load_vs_true_capacity_A.mean()), "corr_variant_B_mean": float(R.corr_output_per_load_vs_true_capacity_B.mean()),
                         "cv_A_mean": float(R.cv_output_per_load_A.mean()), "cv_B_mean": float(R.cv_output_per_load_B.mean())},
     "degradation_rows_with_eff_loss_in_dip_range": float(EV.deg_rows_eff_loss_in_dip_range.mean()), "degradation_rows_below_dip_range": float(EV.deg_rows_eff_loss_below_dip_range.mean()),
     "degradation_days": EV.degradation_days.describe().round(1).to_dict(), "severity": EV.severity.describe().round(2).to_dict(), "shape": EV["shape"].describe().round(2).to_dict()}
(MET / f"x3_{SET}_summary.json").write_text(json.dumps(S, indent=1, default=float))
print(json.dumps(S, indent=1, default=float)[:3000])

# ---------------- figures
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
ids = R.chiller.tolist()
ax[0, 0].bar(ids, R.rated_kw, color=PAL[0]); ax[0, 0].set(title="Rated capacity per chiller", ylabel="kW")
ax[0, 1].bar(ids, R.mean_cop, color=PAL[3]); ax[0, 1].set(title="Mean true COP per chiller", ylabel="COP")
ax[0, 2].bar(ids, R.mean_vib, color=PAL[2]); ax[0, 2].set(title="Mean true vibration per chiller", ylabel="mm/s")
ax[1, 0].bar(ids, R.mean_outdoor, color=PAL[4]); ax[1, 0].set(title="Mean outdoor temperature (site offset)", ylabel="°C")
for typ, c in zip(["mechanical", "heat_transfer", "cooling"], PAL[:3]):
    ax[1, 1].hist(EV[EV["type"] == typ].degradation_days, bins=range(5, 37, 3), alpha=.7, label=typ, color=c)
ax[1, 1].axvline(14, color="k", ls="--"); ax[1, 1].set(title="Degradation duration (dashed = 14-day label window)", xlabel="days", ylabel="events"); ax[1, 1].legend()
ax[1, 2].scatter(EV.severity, EV["shape"], c=[PAL[["mechanical", "heat_transfer", "cooling"].index(t)] for t in EV["type"]]); ax[1, 2].set(title="Severity vs degradation shape exponent", xlabel="severity", ylabel="shape (<1 concave, >1 convex)")
for a in ax.flat[:4]: a.tick_params(axis="x", rotation=45)
fig.suptitle(f"{SET} fleet: equipment, environment and fault-lifecycle variation (variant A; experimental generator)"); fig.tight_layout(); fig.savefig(FIG / f"x3_{SET}_fleet_variation.png", dpi=110); plt.close(fig)
fig, ax = plt.subplots(figsize=(14, 4 + len(ids) * .3))
for i, cid in enumerate(ids):
    for e in EV[EV.chiller == cid].itertuples():
        ax.barh(i, (e.onset - e.degradation_start).days, left=e.degradation_start, color=PAL[2], height=.5)
        ax.barh(i, max((e.fault_end - e.onset).total_seconds() / 86400, .3), left=e.onset, color=PAL[1], height=.5)
        ax.barh(i, (e.recovery_end - e.fault_end).total_seconds() / 86400, left=e.fault_end, color=PAL[3], height=.5)
ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids); ax.set(title="Randomised fault lifecycles per chiller (yellow = degradation, red = fault, teal = recovery)", xlabel="date")
fig.tight_layout(); fig.savefig(FIG / f"x3_{SET}_fault_lifecycles.png", dpi=110); plt.close(fig)
# healthy vs degraded, one event per type
fig, ax = plt.subplots(3, 3, figsize=(15, 9)); d0 = dirsA[0]
shown = {}
for d in dirsA:
    ph = pd.read_csv(d / "metadata/physics_truth.csv.gz", parse_dates=["Timestamp"]).set_index("Timestamp")
    for e in fio.meta(d, "fault_events.csv").itertuples():
        if e.type in shown: continue
        shown[e.type] = 1; j = len(shown) - 1
        w = ph[(ph.index >= e.onset - pd.Timedelta(days=40)) & (ph.index <= e.recovery_end + pd.Timedelta(days=5))]
        for i, (c, lab) in enumerate([("Vibration_mm_s", "vibration mm/s"), ("COP", "COP"), ("Supply_Air_Temp_C", "supply air °C")]):
            ax[i, j].plot(w.index, w[c].rolling(96, min_periods=1).mean(), color=PAL[0]); ax[i, j].axvline(e.degradation_start, color=PAL[2]); ax[i, j].axvline(e.onset, color=PAL[1]); ax[i, j].set_ylabel(lab)
            if i == 0: ax[i, j].set_title(f"{d.name} {e.event_id} ({e.type}): 24 h mean; yellow = degradation start, red = onset", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / f"x3_{SET}_healthy_vs_degraded.png", dpi=110); plt.close(fig)
# shortcut A vs B
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, tag in zip(ax, "AB"):
    r, ok = tmp[(ids[0], tag)]; ph = pd.read_csv(dirsA[0] / "metadata/physics_truth.csv.gz", parse_dates=["Timestamp"]).set_index("Timestamp")
    opl = (r["Power_kW"] * r["COP"] / r["Chiller_Load_%"])[ok]
    a.scatter(ph["capacity_kw"][ok][::20], opl[::20], s=3, alpha=.4, color=PAL[0]); a.set(title=f"Variant {tag}: Power×COP/Load vs true available capacity ({ids[0]})", xlabel="true available capacity (kW)", ylabel="Power×COP/Load (kW per 100 %)")
fig.tight_layout(); fig.savefig(FIG / f"x3_{SET}_shortcut_variants.png", dpi=110); plt.close(fig)
