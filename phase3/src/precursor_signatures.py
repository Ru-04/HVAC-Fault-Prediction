"""Event-aligned precursor analysis (urgent final investigation, Parts 2 and 5).   python phase3/src/precursor_signatures.py A|B
   ->  phase3/outputs/precursors/{windows,signature_rates,onset_lead,no_signature,hidden_effect}_{A,B}.csv
Windows: mean of the daily series over the last L = 30, 21, 14, 10, 7, 3 days before onset (all causal, load/weather-adjusted against the chiller's own
first 30 healthy days; see fault_patterns.py). Null: the same window ending on healthy days. A "signature" at lead L means at least one signal of the
fault family exceeds the healthy 95th percentile; the same rule is applied to healthy windows to give the false-signature rate.
HIDDEN simulator metadata (degradation start, ramp shape, severity) is used in hidden_effect only, to DIAGNOSE what the data could contain; it is never a model input."""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import p3common as C
import fault_patterns as FP

LEADS = (30, 21, 14, 10, 7, 3)
SER = FP.SERIES
FAM = {"mechanical": ["vib_level", "vib_variability"], "heat_transfer": ["efficiency_loss", "power_excess", "capacity_drop", "supply_warm"],
       "cooling": ["supply_warm", "indoor_warm", "capacity_drop", "dt_resid"]}


def main(variant):
    warnings.filterwarnings("ignore")
    out = C.out_dir("precursors")
    chillers = C.fleet.load_set("development", variant, "P0")
    E, Hh, series_ev = [], [], {}
    EL, HL = [], []                                       # lead-aligned: 3-day mean ending L days before onset (what a model sees at that moment)
    for cid, ch in sorted(chillers.items()):
        d = FP.daily_series(ch["data"]); days = d.index
        busy = np.zeros(len(days), bool)
        ev = ch["events"].sort_values("onset")
        for e in ev.itertuples():
            a = (e.degradation_start - pd.Timedelta(days=3)).normalize()
            busy |= np.asarray((days >= a) & (days <= (e.recovery_end + pd.Timedelta(days=3)).normalize()))
        quiet = ~busy & (np.arange(len(days)) >= 70)
        ref = d[SER][quiet]; med, mad = ref.median(), (ref - ref.median()).abs().median() * 1.4826
        z = (d[SER] - med) / mad.replace(0, np.nan)
        series_ev[cid] = z
        for L in LEADS:
            m = z.rolling(L, min_periods=max(2, L // 2)).mean().shift(1)             # mean of days t-L .. t-1 for a day t
            clear = pd.Series(busy, index=days).astype(float).rolling(L + 1).max().eq(0).to_numpy() & (np.arange(len(days)) >= 70 + L)
            for t, row in m[clear].iloc[::3].iterrows():
                Hh.append({"chiller": cid, "L": L, **row.to_dict()})
        m3 = z.rolling(3, min_periods=2).mean()
        clear3 = pd.Series(busy, index=days).astype(float).rolling(4).max().eq(0).to_numpy() & (np.arange(len(days)) >= 70)
        for t, row in m3[clear3].iloc[::3].iterrows():
            HL.append({"chiller": cid, **row.to_dict()})
        for e in ev.itertuples():
            t = e.onset.normalize()
            if t - pd.Timedelta(days=30) < days[70]:
                continue
            for L in LEADS:
                tt = t - pd.Timedelta(days=L)
                if tt in m3.index and m3.loc[tt].notna().any():
                    EL.append({"chiller": cid, "event": e.event_id, "type": e.type, "L": L, **m3.loc[tt].to_dict()})
            for L in LEADS:
                seg = z.loc[t - pd.Timedelta(days=L): t - pd.Timedelta(days=1)]
                if len(seg) >= max(2, L // 2):
                    E.append({"chiller": cid, "event": e.event_id, "type": e.type, "L": L, **seg.mean().to_dict()})
    E, Hh = pd.DataFrame(E), pd.DataFrame(Hh)
    q95 = {L: Hh[Hh.L == L][SER].quantile(.95) for L in LEADS}
    # --- windows table (AUC, medians, detectable share) with counts
    rows = []
    for typ in ["all", "mechanical", "heat_transfer", "cooling"]:
        e0 = E if typ == "all" else E[E.type == typ]
        for L in LEADS:
            for s in SER:
                p, n = e0[e0.L == L][s].dropna(), Hh[Hh.L == L][s].dropna()
                if len(p) >= 8:
                    rows.append({"variant": variant, "type": typ, "last_days": L, "signal": s, "events": len(p), "healthy_windows": len(n),
                                 "auc": roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]), "median_z_events": p.median(), "median_z_healthy": n.median(),
                                 "share_events_above_healthy_q95": float((p > q95[L][s]).mean()), "healthy_share_above_q95": float((n > q95[L][s]).mean())})
    pd.DataFrame(rows).to_csv(out / f"windows_{variant}.csv", index=False)
    EL, HL = pd.DataFrame(EL), pd.DataFrame(HL)
    q3 = HL[SER].quantile(.95)
    al = []
    for typ in ["all", "mechanical", "heat_transfer", "cooling"]:
        e0 = EL if typ == "all" else EL[EL.type == typ]
        for L in LEADS:
            for sg in SER:
                p, n = e0[e0.L == L][sg].dropna(), HL[sg].dropna()
                if len(p) >= 8:
                    al.append({"variant": variant, "type": typ, "lead_days": L, "signal": sg, "events": len(p), "healthy_windows": len(n), "auc": roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]),
                               "share_events_above_healthy_q95": float((p > q3[sg]).mean()), "healthy_share_above_q95": float((n > q3[sg]).mean())})
    pd.DataFrame(al).to_csv(out / f"at_lead_{variant}.csv", index=False)
    alr = []
    for typ, sigs in FAM.items():
        for L in LEADS:
            p = EL[(EL.type == typ) & (EL.L == L)]
            alr.append({"variant": variant, "type": typ, "lead_days": L, "events": len(p), "share_with_signature": float(np.column_stack([(p[x] > q3[x]).to_numpy() for x in sigs]).any(axis=1).mean()),
                        "healthy_false_signature_rate": float(np.column_stack([(HL[x] > q3[x]).to_numpy() for x in sigs]).any(axis=1).mean())})
    pd.DataFrame(alr).to_csv(out / f"at_lead_rates_{variant}.csv", index=False)
    # --- family signature rates vs the same rule on healthy windows
    rates = []
    for typ, sigs in FAM.items():
        for L in LEADS:
            p = E[(E.type == typ) & (E.L == L)]; n = Hh[Hh.L == L]
            fp_ = np.column_stack([(p[s] > q95[L][s]).to_numpy() for s in sigs]).any(axis=1)
            fn = np.column_stack([(n[s] > q95[L][s]).to_numpy() for s in sigs]).any(axis=1)
            rates.append({"variant": variant, "type": typ, "last_days": L, "events": len(p), "with_signature": int(fp_.sum()), "share_with_signature": fp_.mean(),
                          "healthy_windows": len(n), "healthy_false_signature_rate": fn.mean(), "excess": fp_.mean() - fn.mean()})
    pd.DataFrame(rates).to_csv(out / f"signature_rates_{variant}.csv", index=False)
    # --- how early does each signal's change begin (smoothed 3 days above the daily healthy q95, held on at least 70 % of days to onset)
    ref_all = pd.concat([series_ev[c][SER] for c in series_ev])
    dq = ref_all.rolling(3).mean().quantile(.95)
    onset_rows = []
    for cid, ch in sorted(chillers.items()):
        z = series_ev[cid]; sm = z[SER].rolling(3, min_periods=2).mean()
        for e in ch["events"].itertuples():
            t = e.onset.normalize()
            if t - pd.Timedelta(days=30) < z.index[70]:
                continue
            seg = sm.loc[t - pd.Timedelta(days=30): t - pd.Timedelta(days=1)]
            for s in SER:
                above = (seg[s] > dq[s]).to_numpy(); lead = np.nan
                for i in range(len(above) - 3):                              # earliest start whose remaining days are mostly above
                    if above[i:].mean() >= .7 and above[i]:
                        lead = len(above) - i; break
                onset_rows.append({"event": e.event_id, "type": e.type, "signal": s, "lead_days": lead})
    ol = pd.DataFrame(onset_rows)
    summ = ol.groupby(["type", "signal"]).lead_days.agg(events="size", with_onset=lambda x: int(x.notna().sum()), median_lead=lambda x: x.median(), p25=lambda x: x.quantile(.25), p75=lambda x: x.quantile(.75)).reset_index()
    summ.insert(0, "variant", variant); summ.to_csv(out / f"onset_lead_{variant}.csv", index=False)
    # --- hidden effect: what the data could contain (diagnosis only)
    hid = []
    for cid, ch in sorted(chillers.items()):
        for e in ch["events"].itertuples():
            lead_deg = (e.onset - e.degradation_start).total_seconds() / 86400
            row = {"event": e.event_id, "chiller": cid, "type": e.type, "degradation_lead_days": lead_deg, "shape": e.shape, "severity": e.severity}
            for L in (14, 10, 7, 3):
                p = max(0.0, 1 - L / lead_deg); row[f"effect_at_{L}d"] = e.severity * p ** e.shape
            hid.append(row)
    H = pd.DataFrame(hid)
    sig = E[E.L == 7].set_index("event")
    fam_hit = {}
    for e in H.itertuples():
        if e.event in sig.index:
            r = sig.loc[e.event]; fam_hit[e.event] = {L: bool(any(E[(E.event == e.event) & (E.L == L)][s].iloc[0] > q95[L][s] for s in FAM[e.type])) for L in (14, 7)} if len(E[(E.event == e.event) & (E.L == 14)]) else None
    H["signature_14d"] = H.event.map(lambda x: (fam_hit.get(x) or {}).get(14)); H["signature_7d"] = H.event.map(lambda x: (fam_hit.get(x) or {}).get(7))
    H.insert(0, "variant", variant); H.to_csv(out / f"hidden_effect_{variant}.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rates).round(2).to_string(index=False))
    print(summ[summ.with_onset >= 10].round(1).to_string(index=False))
    for c in ("effect_at_14d", "effect_at_7d", "effect_at_3d"):
        print(c, H.groupby("type")[c].median().round(2).to_dict(), "share > .15:", H.groupby("type")[c].apply(lambda x: (x > .15).mean()).round(2).to_dict())
    print("events with signature at 14d / 7d by effect tercile at 14d:")
    H["tercile14"] = pd.qcut(H.effect_at_14d.rank(method="first"), 3, labels=["low", "mid", "high"])
    print(H.groupby("tercile14").agg(events=("event", "size"), sig14=("signature_14d", "mean"), sig7=("signature_7d", "mean")).round(2))


if __name__ == "__main__":
    main(sys.argv[1])
