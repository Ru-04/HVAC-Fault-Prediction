"""Why does no model warn early for half of the faults?  Diagnostic on the development chillers, 14-day horizon.
Simulator metadata (degradation start, severity, type) is used ONLY here, to group results; no model receives it.
   python experiments/diagnostics/detection_difficulty.py A  ->  outputs/exp/metrics/detect_<v>_*.csv"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import numpy as np, pandas as pd
import matrix, alert_eval
from oof_analysis import OOF
from phase2 import fleet, feats, alerts, metrics, frozen_eval as FE

MET = ROOT / "outputs/exp/metrics"; DAY = 96
# commissioning-referenced, load/weather-adjusted residuals and the direction in which a fault moves them is not assumed (absolute value)
SIGNALS = ["c_cop_dev", "c_vib_dev", "c_supply_dev", "c_cop_load_resid", "c_power_load_resid"]


def observability(variant, chillers):
    """Is there a visible departure from the chiller's own healthy behaviour L days before onset?  Statistic = largest absolute robust z of the
    24 h means of the five commissioning residuals; the alarm level is that chiller's healthy 95th / 99th percentile (5 % / 1 % false rate)."""
    rows = []
    for cid, ch in sorted(chillers.items()):
        d = ch["data"]
        X = feats.enhanced(d)[0]
        Z = []
        for name in SIGNALS:
            s = X[f"{name}_mean_24h"]
            base = s.iloc[15 * DAY:30 * DAY].dropna()
            sig = max(1.4826 * float(np.median(np.abs(base - base.median()))), 1e-6)
            Z.append(np.abs((s - base.median()) / sig).to_numpy())
        S = np.nanmax(np.vstack(Z), axis=0)
        ev = ch["events"]
        hidden = pd.read_csv(ROOT / f"data/fleet_v3/development/variant_{variant}/{cid}/metadata/row_scenarios.csv.gz", parse_dates=["Timestamp"]).drop_duplicates("Timestamp").set_index("Timestamp")["hidden_degradation"]
        healthy = ~d["is_gap"].to_numpy() & (np.arange(len(d)) >= 30 * DAY)
        for e in ev.itertuples():
            healthy &= ~((d.index >= e.degradation_start) & (d.index < e.recovery_end))
        p95, p99 = np.nanpercentile(S[healthy], [95, 99])
        for e in ev.itertuples():
            o = int(np.searchsorted(d.index, e.onset))
            row = {"cid": cid, "event": e.event_id, "type": e.type, "severity": e.severity, "shape": e.shape,
                   "degradation_days": (e.onset - e.degradation_start).total_seconds() / 86400, "healthy_p95": p95,
                   "hidden_level_7d": float(hidden.get(e.onset - pd.Timedelta(days=7), np.nan))}
            for L in (14, 7, 3, 1):
                t = o - L * DAY
                v = S[t] if t >= 30 * DAY else np.nan
                row[f"visible95_{L}d"] = bool(v > p95) if np.isfinite(v) else np.nan
                row[f"visible99_{L}d"] = bool(v > p99) if np.isfinite(v) else np.nan
                row[f"degrading_{L}d"] = bool(row["degradation_days"] >= L)
            rows.append(row)
    return pd.DataFrame(rows)


def main(variant):
    import warnings; warnings.filterwarnings("ignore", message="All-NaN slice")
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    chillers = fleet.load_set("development", variant, "P0")
    obs = observability(variant, chillers); obs.to_csv(MET / f"detect_{variant}_observability.csv", index=False)
    print("observability done", flush=True)

    specs = {k: ("job", matrix.jid(k, sel["lstm_featureset" if k == "lstm" else "featureset"], c, 14)) for k, c in sel["best"].items()}
    specs["hybrid_rf_calendar"] = ("job", "ens__hyb_rf_cal")
    specs["rule_vibration"] = ("rule", "vibration"); specs["rule_calendar"] = ("rule", "calendar")
    budgets = (0.25, 0.5, 1.0, 2.0, 3.0)
    ev_rows, budget_rows, sustain, penalty, base = [], [], [], [], []
    for name, spec in specs.items():
        _, _, (units, cl, stats, f1) = alert_eval.evaluate("development", variant, "P0", name, spec, h=14, budgets=(0.5,))
        fold = np.array([u["fold"] for u in units])
        chosen = {}
        for b in budgets:
            tot = np.zeros((len(units), len(alerts.STAT)))
            for k in range(4):
                j = alerts.select(stats, cl, f1, fold != k, b); chosen[(b, k)] = j
                if j is None:
                    for col in ("faults", "rows", "scored_rows"): tot[fold == k, alerts.STAT.index(col)] = stats[0][fold == k, alerts.STAT.index(col)]
                else: tot[fold == k] = stats[j][fold == k]
            budget_rows.append({"candidate": name, "budget": b, **alerts.summarize(tot, np.ones(len(units), bool))})
        # per-event behaviour at the 0.5 budget (nested)
        ys, ss, ys_masked = [], [], []
        for u in units:
            k, cid = u["fold"], u["chiller"]
            j = chosen[(0.5, k)]
            if j is None: continue
            sm, thr, kk, close = cl[j]
            _, leads, starts, state = alerts.evaluate_unit(u, thr, kk, close, sm, want_leads=True)
            d = chillers[cid]["data"]; start = int(np.searchsorted(d.index, pd.Timestamp(fleet.CUTS[k])))
            score = u["score"][sm]; above = np.nan_to_num(score, nan=-np.inf) >= thr
            ev = chillers[cid]["events"]
            early_window = np.zeros(u["n"], bool)          # degrading, but more than 14 d before onset: labelled "no fault within 14 d"
            for e in ev.itertuples():
                o = int(np.searchsorted(d.index, e.onset)) - start
                a = int(np.searchsorted(d.index, e.degradation_start)) - start
                early_window[max(a, 0):max(o - 14 * DAY, 0)] = True
            quiet = u["scored"] & ~np.isnan(score) & (u["label"] == 0) & ~early_window
            level = float(np.percentile(score[quiet], 95)) if quiet.any() else np.nan
            for o, lead in zip(u["onsets"], leads):
                e = ev[ev["onset"] == d.index[start + int(o)]]
                t7 = int(o) - 7 * DAY
                day = score[max(t7 - DAY, 0):t7 + 1] if t7 >= 0 else np.array([])
                day = day[~np.isnan(day)]
                lo, hi = max(int(o) - 14 * DAY, 0), max(int(o) - 7 * DAY, 0)
                run = best_run = 0
                for a in above[lo:hi]:
                    run = run + 1 if a else 0; best_run = max(best_run, run)
                is_early = lead is not None and lead >= 7
                ev_rows.append({"candidate": name, "cid": cid, "event": e.event_id.iloc[0] if len(e) else None, "type": e.type.iloc[0] if len(e) else None,
                                "severity": float(e.severity.iloc[0]) if len(e) else np.nan, "detected": lead is not None, "early": is_early, "lead_days": lead,
                                "score_above_healthy_p95_at_7d": bool(np.median(day) > level) if len(day) and np.isfinite(level) else np.nan})
                if not is_early:
                    had_window = hi - lo >= 7 * DAY
                    sustain.append({"candidate": name, "window_in_segment": had_window, "any_exceedance": bool(above[lo:hi].any()), "run_reached_k": bool(best_run >= kk),
                                    "alert_already_open": bool(state[lo:hi].any()), "k_rows": kk})
            n_false = n_false_early = 0
            fault, H = u["fault"], 14 * DAY
            onsets = list(u["onsets"])
            for s0 in starts:
                if fault[s0] != 1 and not any(0 < o - s0 <= H for o in onsets) and s0 + H <= u["n"]:
                    n_false += 1; n_false_early += bool(early_window[s0])
            m = u["scored"] & ~np.isnan(score)
            penalty.append({"candidate": name, "false_alerts": n_false, "false_during_early_degradation": n_false_early,
                            "above_rows_negative": int((above & m & (u["label"] == 0)).sum()), "above_rows_negative_early_degradation": int((above & m & (u["label"] == 0) & early_window).sum()),
                            "negative_rows": int((m & (u["label"] == 0)).sum()), "early_degradation_negative_rows": int((m & (u["label"] == 0) & early_window).sum())})
            raw = u["score"]["none"]; mm = u["scored"] & ~np.isnan(raw)
            ys.append(u["label"][mm]); ss.append(raw[mm]); ys_masked.append(~(early_window[mm] & (u["label"][mm] == 0)))
            healthy = mm & (u["label"] == 0) & ~early_window
            base.append({"candidate": name, "cid": cid, "healthy_median_score": float(np.median(raw[healthy])) if healthy.any() else np.nan})
        y, s, keep = np.concatenate(ys), np.concatenate(ss), np.concatenate(ys_masked)
        a, b_ = metrics.row_summary(y, s), metrics.row_summary(y[keep], s[keep])
        for r in penalty:
            if r["candidate"] == name: r.update({"lift_registered_label": a["lift"], "lift_excluding_early_degradation_rows": b_["lift"]})
        print(name, "done", flush=True)
    pd.DataFrame(ev_rows).to_csv(MET / f"detect_{variant}_events.csv", index=False)
    pd.DataFrame(budget_rows).to_csv(MET / f"detect_{variant}_budgets.csv", index=False)
    pd.DataFrame(sustain).to_csv(MET / f"detect_{variant}_missed.csv", index=False)
    pd.DataFrame(penalty).to_csv(MET / f"detect_{variant}_label.csv", index=False)
    base = pd.DataFrame(base)
    params = pd.DataFrame([{"cid": c, **{k: v for k, v in json.loads((ROOT / f"data/fleet_v3/development/variant_{variant}/{c}/chiller.json").read_text())["params"].items() if isinstance(v, (int, float))}}
                           for c in sorted(chillers)])
    base.merge(params, on="cid").to_csv(MET / f"detect_{variant}_equipment.csv", index=False)

    o = obs
    print("\nevents", len(o), "| degrading >=7 d before onset:", round(o.degrading_7d.mean(), 3), "| visible at 7 d (5% false rate):", round(o.visible95_7d.mean(), 3), "| (1%):", round(o.visible99_7d.mean(), 3))
    print(o.groupby("type")[["degrading_7d", "visible95_14d", "visible95_7d", "visible95_3d", "visible95_1d", "visible99_7d"]].mean().round(3).to_string())
    o = o.assign(sev=pd.qcut(o.severity, 3, labels=["low", "mid", "high"]))
    print(o.groupby("sev", observed=True)[["visible95_7d", "visible95_3d", "visible99_7d"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
