"""Phase 3 pattern analysis: what do the available sensors do in the 30 / 21 / 14 / 7 days before each labelled fault?
   python phase3/src/fault_patterns.py A|B  ->  phase3/outputs/patterns/*.csv
Development chillers only (24 per variant). Event onsets are used here to ORGANISE THE ANALYSIS, never as a model input.

Available measurements: outdoor/indoor temperature, humidity, load, supply and return air temperature, power, COP, vibration.
There is NO pressure, flow or current column in this data set, so none can be analysed.

Series (daily means of 15-minute values; every one is load- and weather-adjusted against the chiller's own first 30 days, so a load change
alone does not show up as a pattern; positive = worse):
  vib_level, vib_variability, efficiency_loss, power_excess, supply_warm, indoor_warm, capacity_drop   (p03_detect.signals)
  dt_resid   supply-return temperature difference minus what load and weather explain (commissioning fit, sign: smaller dT = worse)
  dt_raw     the plain return - supply difference (shows what load alone does)
Null: daily means of the same series over healthy stretches (no degradation, fault or recovery inside the window; false-precursor disturbances ARE left in), standardised per chiller.
Per series, per lead-day bin and fault family: AUC of event days vs healthy days (0.5 = no information), median standardised level,
share of events whose bin mean is above the healthy 90th percentile. A pattern is called EARLY only if the AUC is >= .60 in the
bin itself and in every later bin back to day -7 (so a late change that is merely extended backwards does not count)."""
import sys, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import p3common as C
import p03_detect as P3
import p07b_physics as P7
import features as F

DAY = 96
BINS = [(30, 22), (21, 15), (14, 8), (7, 1)]      # (far, near): days before onset
SERIES = ["vib_level", "vib_variability", "efficiency_loss", "power_excess", "supply_warm", "indoor_warm", "capacity_drop", "dt_resid", "dt_raw"]
FAMILY = {"mechanical": ["vib_level", "vib_variability"], "heat_transfer": ["efficiency_loss", "power_excess", "capacity_drop", "supply_warm", "dt_resid"],
          "cooling": ["supply_warm", "indoor_warm", "capacity_drop", "dt_resid"]}


def daily_series(data):
    sig = P3.signals(data)
    s, comm, r = P7.commissioning(data)
    sig["dt_resid"] = -r["cooling_dt"]                       # smaller dT than expected = worse
    sig["dt_raw"] = s["cooling_dt"]
    sig[data["is_gap"]] = np.nan
    d = sig.resample("1D").mean()
    d["load"] = data["Chiller_Load_%"].resample("1D").mean()
    return d


def main(variant):
    warnings.filterwarnings("ignore")
    out = C.out_dir("patterns")
    chillers = C.fleet.load_set("development", variant, "P0")
    rows_event, rows_healthy, profile, shapes, co = [], [], [], [], []
    for cid, ch in sorted(chillers.items()):
        data, ev = ch["data"], ch["events"].sort_values("onset")
        d = daily_series(data)
        days = d.index
        busy = np.zeros(len(days), bool)
        for e in ev.itertuples():
            a = (e.degradation_start - pd.Timedelta(days=3)).normalize()
            busy |= np.asarray((days >= a) & (days <= (e.recovery_end + pd.Timedelta(days=3)).normalize()))
        quiet = ~busy & (np.arange(len(days)) >= 70)
        ref = d[SERIES][quiet]
        med, mad = ref.median(), (ref - ref.median()).abs().median() * 1.4826
        z = (d[SERIES] - med) / mad.replace(0, np.nan)
        z["load"] = d["load"]
        # healthy bin means: windows of the same shape ending on healthy days
        for far, near in BINS:
            w = far - near + 1
            bm = z[SERIES].rolling(w, min_periods=max(2, w // 2)).mean().shift(near)         # mean of days (t-far .. t-near) for a day t
            clear = pd.Series(busy, index=days).astype(float).rolling(far + 1).max().eq(0)      # no affected day inside the bin or between
            ok = clear.to_numpy() & (np.arange(len(days)) >= 70 + far)
            sel = bm[ok].iloc[::3]
            for c in SERIES:
                for v in sel[c].dropna():
                    rows_healthy.append((cid, c, f"{far}-{near}", v))
        for e in ev.itertuples():
            t = e.onset.normalize()
            typ = e.type
            if (t - pd.Timedelta(days=30)) < days[70]:
                continue
            win = z.loc[t - pd.Timedelta(days=30): t - pd.Timedelta(days=1)]
            if win[SERIES].isna().all(axis=None) or len(win) < 20:
                continue
            for c in SERIES:
                for far, near in BINS:
                    seg = z[c].loc[t - pd.Timedelta(days=far): t - pd.Timedelta(days=near)]
                    if seg.notna().sum() >= max(2, (far - near + 1) // 2):
                        rows_event.append((cid, e.event_id, typ, c, f"{far}-{near}", float(seg.mean())))
            for lag in range(1, 31):
                v = z.loc[t - pd.Timedelta(days=lag)] if (t - pd.Timedelta(days=lag)) in z.index else None
                if v is not None:
                    for c in SERIES:
                        profile.append((cid, e.event_id, typ, c, lag, float(v[c])))
            # gradual vs sudden: monotone drift over 30 days vs a late jump
            for c in SERIES:
                y = z[c].loc[t - pd.Timedelta(days=30): t - pd.Timedelta(days=1)].dropna()
                if len(y) >= 20:
                    rho = spearmanr(np.arange(len(y)), y.to_numpy())[0]
                    early = y.iloc[: len(y) // 2].mean(); late = y.iloc[-7:].mean(); mid = y.iloc[len(y) // 2: -7].mean()
                    shapes.append((cid, e.event_id, typ, c, float(rho), float(early), float(mid), float(late)))
            # co-movement: how many of the family's series are above 1.5 healthy-sd in the last 14 days
            for near, far, lab in ((1, 14, "14d"), (1, 7, "7d")):
                seg = z[SERIES].loc[t - pd.Timedelta(days=far): t - pd.Timedelta(days=near)].mean()
                co.append((cid, e.event_id, typ, lab, int((seg[[s for s in SERIES if s != "dt_raw"]] > 1.0).sum())))
    ev = pd.DataFrame(rows_event, columns=["chiller", "event", "type", "series", "bin", "z"])
    hl = pd.DataFrame(rows_healthy, columns=["chiller", "series", "bin", "z"])
    # --- bin table: AUC, medians, share above healthy q90
    tab = []
    for typ in ["all", "mechanical", "heat_transfer", "cooling"]:
        e0 = ev if typ == "all" else ev[ev.type == typ]
        for c in SERIES:
            for far, near in BINS:
                b = f"{far}-{near}"
                pos = e0[(e0.series == c) & (e0.bin == b)]
                neg = hl[(hl.series == c) & (hl.bin == b)]
                if len(pos) < 8 or len(neg) < 30:
                    continue
                q90 = neg.z.quantile(.9)
                tab.append({"variant": variant, "type": typ, "series": c, "bin_days_before": b, "events": len(pos), "healthy_windows": len(neg),
                            "auc": roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos.z, neg.z]),
                            "median_z": pos.z.median(), "healthy_median_z": neg.z.median(), "share_above_healthy_q90": float((pos.z > q90).mean()),
                            "chillers_with_median_above_q90": float(pos.groupby("chiller").z.median().gt(q90).mean())})
    tab = pd.DataFrame(tab)
    tab.to_csv(out / f"bins_{variant}.csv", index=False)
    # --- earliest reliable lead
    first = []
    for (typ, c), g in tab.groupby(["type", "series"]):
        g = g.set_index("bin_days_before")
        lead = None
        for lo_hi in ["7-1", "14-8", "21-15", "30-22"]:
            if lo_hi in g.index and g.loc[lo_hi, "auc"] >= .60:
                lead = lo_hi
            else:
                break
        first.append({"variant": variant, "type": typ, "series": c, "earliest_bin_with_auc_ge_60_contiguous": lead or "none",
                      "auc_7": g.auc.get("7-1", np.nan), "auc_14": g.auc.get("14-8", np.nan), "auc_21": g.auc.get("21-15", np.nan), "auc_30": g.auc.get("30-22", np.nan)})
    pd.DataFrame(first).to_csv(out / f"earliest_{variant}.csv", index=False)
    pd.DataFrame(profile, columns=["chiller", "event", "type", "series", "days_before", "z"]).to_csv(out / f"profile_{variant}.csv.gz", index=False)
    sh = pd.DataFrame(shapes, columns=["chiller", "event", "type", "series", "spearman_30d", "first_half", "middle", "last_7d"])
    sh["pattern"] = np.where((sh.spearman_30d > .35) & (sh.middle > sh.first_half + .3), "gradual rise",
                             np.where((sh.last_7d - sh.middle > 1.0) & (sh.spearman_30d <= .35), "late jump", "none/flat"))
    sh.to_csv(out / f"shapes_{variant}.csv", index=False)
    pd.DataFrame(co, columns=["chiller", "event", "type", "window", "n_series_above_1sd"]).to_csv(out / f"comovement_{variant}.csv", index=False)
    # healthy comparison for co-movement
    print(variant, "events analysed", ev.event.nunique(), "healthy windows", len(hl))
    print(tab[tab.type == "all"].pivot_table(index="series", columns="bin_days_before", values="auc").round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
