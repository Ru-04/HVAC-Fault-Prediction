"""P03: what could ANY detector see before each development fault?  Simulator metadata is used here only, never as a model input.
   python phase3/src/p03_detect.py A  ->  phase3/outputs/p03/{episodes,leads,signal_auc,classes,thresholds}_A.csv

Signals (all causal, each referenced to the chiller's own first 30 days, signed so that positive = worse):
  vib_level, vib_variability, efficiency_loss, power_excess, supply_warm, indoor_warm, capacity_drop, load_excess
Three baselines, to separate "the information is absent" from "our baseline hides it":
  commissioning  expectation fitted on the chiller's first 30 days (what Phase 2 features do)
  recent         the commissioning residual minus its own median 21-45 days earlier (causal, forgets slow drift)
  ideal          expectation (weather, load, time of day, season) fitted on ALL healthy rows of the chiller. It uses the
                 future and simulator event times: a DIAGNOSTIC CEILING, not something a deployed model could do
Window statistic for lead L: the largest trailing mean (24 h, or 7 d) seen in the 7 days that END L days before onset.
The same statistic is computed on every healthy 7-day window (no event within the window's reach), which gives the chance rate:
  all      every healthy window: a detector cannot know that a week is disturbed, so thresholds come from these
  mimic    healthy windows with a harmless disturbance that imitates a fault (efficiency or capacity dip, false precursor)
  quiet    healthy windows with no sustained disturbance at all (few; reported for comparison only)
Classes, from the strongest signal c (robust units of all healthy windows), Q80/Q95 = percentiles of all, M90 = of mimic:
  strong     c > Q95 and c > M90     clearer than 95 % of healthy weeks and 90 % of mimicking ones
  ambiguous  c > Q95 and c <= M90    unusual, but imitated by harmless disturbances
  weak       Q80 < c <= Q95
  none       c <= Q80
By construction 20 % of healthy windows are at least 'weak' and 5 % are 'strong' or 'ambiguous'."""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import p3common as C
import features as F
from phase2 import feats

DAY = 96
LEADS = (14, 10, 7, 5, 3, 1)
SCALES = {"24h": 1, "7d": 7}
FAMILY = {"mechanical": ["vib_level", "vib_variability"],
          "heat_transfer": ["efficiency_loss", "power_excess", "capacity_drop", "supply_warm"],
          "cooling": ["supply_warm", "indoor_warm", "capacity_drop"]}
SUSTAINED = ("heatwave", "efficiency_dip", "capacity_dip", "setpoint_change", "false_precursor")
MIMIC = ("efficiency_dip", "capacity_dip", "false_precursor")


def signals(data):
    """(DataFrame of the eight signals before averaging)."""
    params, s = feats.commissioning_reference(data)
    dev = F.deviations(s, params["coefficients"])
    comm = np.zeros(len(data), bool); comm[: 30 * DAY] = True
    comm &= (data["Fault"].fillna(0).to_numpy() == 0) & ~data["is_gap"].to_numpy() & (data["n_imputed"].to_numpy() == 0)

    def residual(target, x):
        y = s[target].to_numpy(float); ok = comm & np.isfinite(y) & np.isfinite(x).all(axis=1)
        return pd.Series(y - x @ np.linalg.lstsq(x[ok], y[ok], rcond=None)[0], index=s.index)

    temp = np.column_stack([np.ones(len(s)), s["outdoor_temp"]])
    out = pd.DataFrame({
        "vib_level": dev["vibration_dev"],
        "vib_variability": F.rolling(dev["vibration_dev"], 0.25).std(),
        "efficiency_loss": -dev["cop_load_resid"],
        "power_excess": dev["power_load_resid"],
        "supply_warm": dev["supply_dev"],
        "indoor_warm": dev["indoor_dev"],
        "capacity_drop": -residual("output_per_load", temp),
        "load_excess": residual("load", F.design(s, False)),
    }, index=data.index)
    out[data["is_gap"]] = np.nan
    return out


def recent(sig):
    """Residual minus its median over the 24 days that ended 21 days ago."""
    return sig - sig.rolling(24 * DAY, min_periods=10 * DAY).median().shift(21 * DAY)


def ideal(data, events, disturbances):
    """Diagnostic ceiling: least squares on every healthy, undisturbed row of this chiller (past and future)."""
    s = F.physical_signals(data); idx = data.index
    healthy = ~data["is_gap"].to_numpy() & (data["n_imputed"].to_numpy() == 0)
    for e in events.itertuples():
        healthy &= ~np.asarray((idx >= e.degradation_start) & (idx < e.recovery_end + pd.Timedelta(days=2)))
    for x in disturbances[disturbances.kind.isin(SUSTAINED)].itertuples():
        healthy &= ~np.asarray((idx >= x.start) & (idx <= x.end))
    year = 2 * np.pi * idx.dayofyear.to_numpy() / 365.25
    weather = np.column_stack([F.design(s, False), np.sin(year), np.cos(year), np.sin(2 * year), np.cos(2 * year), np.arange(len(s)) / len(s)])
    with_load = np.column_stack([weather, s["load"], s["load"] ** 2])

    def residual(target, x):
        y = s[target].to_numpy(float); ok = healthy & np.isfinite(y) & np.isfinite(x).all(axis=1)
        return pd.Series(y - x @ np.linalg.lstsq(x[ok], y[ok], rcond=None)[0], index=idx)

    out = pd.DataFrame({"vib_level": residual("vibration", with_load), "efficiency_loss": -residual("cop", with_load),
                        "power_excess": residual("power", with_load), "supply_warm": residual("supply_temp", with_load),
                        "indoor_warm": residual("indoor_temp", with_load), "capacity_drop": -residual("output_per_load", weather),
                        "load_excess": residual("load", weather)}, index=idx)
    out.insert(1, "vib_variability", F.rolling(out["vib_level"], 0.25).std())
    out[data["is_gap"]] = np.nan
    return out


def averaged(sig, days, comm_ok):
    """Trailing mean, expressed in the chiller's commissioning spread of the 24 h mean (days 2-30)."""
    base = F.rolling(sig, 1).mean()
    ref = base.iloc[DAY: 30 * DAY] if comm_ok else base.iloc[45 * DAY:]      # "recent" has no values in the first weeks
    centre = ref.median()
    spread = np.maximum(1.4826 * (ref - centre).abs().median(), 1e-6)
    m = base if days == 1 else F.rolling(sig, days).mean()
    return ((m - centre) / spread).astype("float32")


def main(variant, baseline):
    warnings.filterwarnings("ignore", message="All-NaN")
    out = C.out_dir("p03")
    chillers = C.fleet.load_set("development", variant, "P0")
    names = None
    healthy_rows, event_rows, lead_points = [], [], []
    for cid, ch in sorted(chillers.items()):
        data, ev = ch["data"], ch["events"]
        base = C.ROOT / f"data/fleet_v3/development/variant_{variant}/{cid}/metadata"
        dist = pd.read_csv(base / "disturbances.csv", parse_dates=["start", "end"])
        hidden = pd.read_csv(base / "row_scenarios.csv.gz", parse_dates=["Timestamp"]).drop_duplicates("Timestamp").set_index("Timestamp")["hidden_degradation"]
        if baseline == "commissioning":
            sig = signals(data)
        elif baseline == "recent":
            sig = recent(signals(data))
        else:
            sig = ideal(data, ev, dist)
        names = list(sig.columns)
        Z = {k: averaged(sig, d, baseline == "commissioning") for k, d in SCALES.items()}
        idx = data.index; n = len(idx)
        busy = np.zeros(n, bool)
        for e in ev.itertuples():
            a = min(e.degradation_start, e.onset - pd.Timedelta(days=14))
            busy |= np.asarray((idx >= a) & (idx < e.recovery_end + pd.Timedelta(days=7)))
        kinds = {k_: np.zeros(n, bool) for k_ in SUSTAINED}
        for x in dist[dist.kind.isin(SUSTAINED)].itertuples():
            kinds[x.kind] |= np.asarray((idx >= x.start) & (idx <= x.end))
        gap = data["is_gap"].to_numpy()
        arr = {k: z.to_numpy() for k, z in Z.items()}
        for lo in range(70 * DAY, n - 7 * DAY + 1, 7 * DAY):      # same healthy weeks for every baseline
            hi = lo + 7 * DAY
            if busy[lo:hi].any() or gap[lo:hi].mean() > .2:
                continue
            row = {"cid": cid, **{f"has_{k_}": bool(m_[lo:hi].sum() >= DAY) for k_, m_ in kinds.items()}}
            row["quiet"] = not any(row[f"has_{k_}"] for k_ in SUSTAINED)
            row["mimic"] = any(row[f"has_{k_}"] for k_ in MIMIC)
            for k, a in arr.items():
                for j, nm in enumerate(names):
                    row[f"{nm}|{k}"] = np.nanmax(a[lo:hi, j])
            healthy_rows.append(row)
        for e in ev.itertuples():
            o = int(np.searchsorted(idx, e.onset))
            if o - 21 * DAY < 70 * DAY or o >= n:
                continue                                   # not enough history after commissioning to judge
            deg_days = (e.onset - e.degradation_start).total_seconds() / 86400
            others = ev[(ev.event_id != e.event_id) & (ev.recovery_end > e.onset - pd.Timedelta(days=21)) & (ev.degradation_start < e.onset)]
            around = dist[(dist.kind.isin(SUSTAINED)) & (dist.end >= e.onset - pd.Timedelta(days=14)) & (dist.start <= e.onset)]
            rec = {"cid": cid, "event": e.event_id, "type": e.type, "severity": e.severity, "shape": e.shape, "degradation_start": e.degradation_start, "onset": e.onset,
                   "degradation_days": deg_days, "fault_hours": (e.fault_end - e.onset).total_seconds() / 3600, "other_event_in_prior_21d": len(others),
                   "disturbances_in_prior_14d": ";".join(sorted(set(around.kind))), "outdoor_mean_prior_14d": float(data["Outdoor_Temp_C"].iloc[o - 14 * DAY: o].mean()),
                   "load_mean_prior_14d": float(data["Chiller_Load_%"].iloc[o - 14 * DAY: o].mean())}
            for L in LEADS:
                hi = o - L * DAY; lo = hi - 7 * DAY
                for k, a in arr.items():
                    for j, nm in enumerate(names):
                        rec[f"{nm}|{k}|L{L}"] = np.nanmax(a[lo:hi, j]) if np.isfinite(a[lo:hi, j]).any() else np.nan
                pt = {"cid": cid, "event": e.event_id, "type": e.type, "lead_days": L, "degrading": deg_days >= L,
                      "hidden_level": float(hidden.get(idx[hi], np.nan))}
                for j, nm in enumerate(names):
                    pt[f"{nm}_z"] = float(arr["24h"][hi, j])
                    pt[f"{nm}_share48h_above_2"] = float(np.mean(np.nan_to_num(arr["24h"][hi - 2 * DAY: hi, j]) > 2))
                lead_points.append(pt)
            event_rows.append(rec)
        print(cid, flush=True)

    H = pd.DataFrame(healthy_rows); E = pd.DataFrame(event_rows)
    H.to_csv(out / f"healthy_{variant}_{baseline}.csv", index=False)
    quiet, mimic = H[H.quiet], H[H.mimic]
    # signal-by-signal separability: pre-fault window against every healthy window (0.5 = none, 1 = perfect)
    auc = []
    for k in SCALES:
        for nm in names:
            for L in LEADS:
                for typ in ("all", "mechanical", "heat_transfer", "cooling"):
                    pos = (E if typ == "all" else E[E.type == typ])[f"{nm}|{k}|L{L}"].dropna()
                    neg = H[f"{nm}|{k}"].dropna()
                    neg_quiet = quiet[f"{nm}|{k}"].dropna()
                    auc.append({"variant": variant, "signal": nm, "averaging": k, "lead_days": L, "type": typ, "events": len(pos), "healthy_windows": len(neg),
                                "auc": roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]),
                                "auc_vs_quiet_only": roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg_quiet))], np.r_[pos, neg_quiet])})
    pd.DataFrame(auc).to_csv(out / f"signal_auc_{variant}_{baseline}.csv", index=False)

    centre = {f"{nm}|{k}": H[f"{nm}|{k}"].median() for nm in names for k in SCALES}
    spread = {f"{nm}|{k}": max(1.4826 * (H[f"{nm}|{k}"] - centre[f"{nm}|{k}"]).abs().median(), 1e-6) for nm in names for k in SCALES}

    def composite(table, sigs, suffix, k):
        v = np.vstack([(table[f"{nm}|{k}{suffix}"].to_numpy() - centre[f"{nm}|{k}"]) / spread[f"{nm}|{k}"] for nm in sigs])
        return np.nanmax(v, axis=0)

    def classify(c, q80, q95, m90):
        return np.where(c > max(q95, m90), "strong", np.where(c > q95, "ambiguous", np.where(c > q80, "weak", "none")))

    classes, thresholds = [], []
    for k in SCALES:
        for scope in ("any_signal", "fault_family"):
            groups = [("all", names, E)] if scope == "any_signal" else [(t, FAMILY[t], E[E.type == t]) for t in FAMILY]
            for typ, sigs, table in groups:
                ca, cm = composite(H, sigs, "", k), composite(mimic, sigs, "", k)
                q80, q95, m90 = np.nanquantile(ca, .80), np.nanquantile(ca, .95), np.nanquantile(cm, .90)
                thresholds.append({"variant": variant, "averaging": k, "scope": scope, "type": typ, "q80": q80, "q95": q95, "m90": m90,
                                   "healthy_windows": len(ca), "mimic_windows": len(cm), "quiet_windows": len(quiet),
                                   "mimic_share_above_q95": float(np.mean(cm > q95)),
                                   **{f"share_above_q95_{k_}": float(np.mean(ca[H[f"has_{k_}"].to_numpy()] > q95)) for k_ in SUSTAINED},
                                   "share_above_q95_quiet": float(np.mean(composite(quiet, sigs, "", k) > q95))})
                for L in LEADS:
                    c = composite(table, sigs, f"|L{L}", k)
                    lab = classify(c, q80, q95, m90)
                    for (_, r), x, z in zip(table.iterrows(), c, lab):
                        classes.append({"variant": variant, "averaging": k, "scope": scope, "cid": r.cid, "event": r.event, "type": r.type, "lead_days": L,
                                        "composite": x, "class": z, "degrading": r.degradation_days >= L, "severity": r.severity, "degradation_days": r.degradation_days})
    pd.DataFrame(classes).to_csv(out / f"classes_{variant}_{baseline}.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / f"thresholds_{variant}_{baseline}.csv", index=False)
    E.to_csv(out / f"episodes_{variant}_{baseline}.csv", index=False)
    pd.DataFrame(lead_points).to_csv(out / f"leads_{variant}_{baseline}.csv", index=False)
    print(baseline, "events", len(E), "of", sum(len(c["events"]) for c in chillers.values()), "| healthy windows", len(H), "quiet", len(quiet), "mimic", len(mimic))


if __name__ == "__main__":
    for b in ("commissioning", "recent", "ideal"):
        main(sys.argv[1], b)
