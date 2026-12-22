"""Simulator audit (brief section 23): how much could be predicted with information a real installation does NOT have?
   python phase3/src/audit_ceiling.py A  ->  phase3/outputs/audit/{ceiling,windows}_A.csv

EVERY ROW HERE IS AN ORACLE DIAGNOSTIC. These inputs come from simulator metadata or use future data; no score is saved as a
candidate and none may be quoted as model performance.
Row level (same folds, same rows, same alert procedure as the real models):
  current_rf           the Phase 2 random forest (reference)
  ideal_sensors        residuals against a perfect healthy expectation (fitted on the chiller's whole history)
  ideal_plus_flags     the same, plus which harmless disturbance is active now
  true_health_level    the simulator's hidden degradation level itself, no model (perfect measurement of the machine's state now)
  health_and_history   hidden level with its value 1, 3 and 7 days ago, random forest
  everything           ideal sensors + disturbance flags + hidden level history
Window level (multivariate version of P03): can a classifier that sees ALL signals and indicators of a week separate the week
ending L days before onset from healthy weeks of OTHER chillers? Four chiller groups, out of group."""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score as AP, roc_auc_score, precision_recall_curve
import p3common as C
import p3run, p03_detect
import features as F

DAY = 96
KINDS = ("heatwave", "high_occupancy", "sudden_demand", "vibration_spike", "efficiency_dip", "capacity_dip", "sensor_bias", "false_precursor", "setpoint_change")


def inputs(variant):
    chillers = C.fleet.load_set("development", variant, "P0")
    out = {}
    for cid, ch in sorted(chillers.items()):
        data = ch["data"]; idx = data.index
        base = C.ROOT / f"data/fleet_v3/development/variant_{variant}/{cid}/metadata"
        dist = pd.read_csv(base / "disturbances.csv", parse_dates=["start", "end"])
        hidden = pd.read_csv(base / "row_scenarios.csv.gz", parse_dates=["Timestamp"]).drop_duplicates("Timestamp").set_index("Timestamp")["hidden_degradation"].reindex(idx).fillna(0)
        sig = p03_detect.ideal(data, ch["events"], dist)
        S = pd.DataFrame({f"{n}_{lab}": F.rolling(sig[n], d).mean() for n in sig.columns for lab, d in (("24h", 1), ("72h", 3), ("7d", 7))}, index=idx)
        flags = {}
        for k in KINDS:
            m = np.zeros(len(idx), bool)
            for x in dist[dist.kind == k].itertuples():
                m |= np.asarray((idx >= x.start) & (idx <= max(x.end, x.start + pd.Timedelta(hours=1))))
            flags[f"flag_{k}"] = F.rolling(pd.Series(m.astype(float), index=idx), 1).mean()
        health = pd.DataFrame({"level": hidden, "level_1d": hidden.shift(DAY), "level_3d": hidden.shift(3 * DAY), "level_7d": hidden.shift(7 * DAY)}, index=idx)
        out[cid] = {"sensors": S.astype("float32"), "flags": pd.DataFrame(flags).astype("float32"), "health": health.astype("float32")}
    return out


SETS = {"ideal_sensors": ("sensors",), "ideal_plus_flags": ("sensors", "flags"), "health_and_history": ("health",), "everything": ("sensors", "flags", "health")}


def scores_for(variant, data, parts):
    out = []
    for k in C.FOLDS:
        fold = C.fleet.get_fold("development", variant, "P0", k)
        tr = fold["train"]; y = tr["_y14"].to_numpy(); keep = ~np.isnan(y)
        rows = []
        for cid, g in tr[keep].groupby("_chiller", sort=False):
            rows.append(pd.concat([data[cid][p].iloc[g["_pos"].to_numpy()] for p in parts], axis=1))
        model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=200, max_features="sqrt", n_jobs=3, random_state=42).fit(pd.concat(rows), y[keep].astype(int))
        for it in fold["val"]:
            X = pd.concat([data[it["cid"]][p].iloc[it["start_pos"]:] for p in parts], axis=1)
            s = model.predict_proba(X)[:, 1].astype("float32"); s[it["is_gap"][it["offset"]:]] = np.nan
            out.append(s)
    return out


def summarise(variant, name, sc):
    rs = C.rows(variant, sc)
    y = np.concatenate([r[0] for r in rs]); s = np.concatenate([r[1] for r in rs])
    pr, rc, _ = precision_recall_curve(y, s); pr, rc = pr[:-1], rc[:-1]
    ev = [r for r in p3run.evaluate(variant, name, sc, probability=False) if r["budget"] == .5][0]
    return {"variant": variant, "oracle": name, "ap_pooled": AP(y, s), "roc_auc": roc_auc_score(y, s), "best_recall_at_precision_80": float(rc[pr >= .8].max()) if (pr >= .8).any() else 0.0,
            "best_precision_at_recall_60": float(pr[rc >= .6].max()), "early7_share": ev["early7_share"], "detected_share": ev["detected_share"],
            "alert_precision": ev["alert_precision"], "fa_per_chiller_month": ev["fa_per_chiller_month"]}


def windows(variant):
    """Multivariate window separability, chiller groups held out."""
    out = C.out_dir("audit"); p03 = C.out_dir("p03"); p07 = C.out_dir("p07b")
    rows = []
    for baseline in ("recent", "ideal"):
        E = pd.read_csv(p03 / f"episodes_{variant}_{baseline}.csv"); H = pd.read_csv(p03 / f"healthy_{variant}_{baseline}.csv")
        names = [c for c in H.columns if "|" in c]
        sources = {"signals": (E, H, names)}
        if baseline == "recent" and (p07 / f"indicator_events_{variant}.csv").exists():
            IE = pd.read_csv(p07 / f"indicator_events_{variant}.csv"); IH = pd.read_csv(p07 / f"indicator_healthy_{variant}.csv")
            sources["indicators"] = (IE, IH, [c for c in IH.columns if c.startswith("i_")])
        cids = sorted(H.cid.unique())
        group = {c: i % 4 for i, c in enumerate(np.random.default_rng(7).permutation(cids))}
        for lead in (14, 7, 3, 1):
            tables = []
            for label, (ev, he, cols) in sources.items():
                if label == "indicators":
                    if lead == 1:
                        continue
                    P = ev[ev.lead_days == lead].set_index(["cid", "event"])[cols]
                else:
                    P = ev.set_index(["cid", "event"])[[f"{c}|L{lead}" for c in cols]].set_axis(cols, axis=1)
                tables.append((label, P, he[["cid"] + cols], cols))
            combos = [t for t in tables] + ([("signals+indicators", tables[0][1].join(tables[1][1], how="inner"),
                                               pd.concat([tables[0][2], tables[1][2].drop(columns="cid")], axis=1), tables[0][3] + tables[1][3])]
                                             if len(tables) == 2 and len(tables[0][2]) == len(tables[1][2]) else [])
            for label, P, N, cols in combos:
                X = np.vstack([P[cols].to_numpy(float), N[cols].to_numpy(float)])
                y = np.r_[np.ones(len(P)), np.zeros(len(N))].astype(int)
                g = np.array([group[c] for c in list(P.index.get_level_values(0)) + list(N.cid)])
                X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
                score = np.zeros(len(y))
                for k in range(4):
                    m = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt", n_jobs=3, random_state=42).fit(X[g != k], y[g != k])
                    score[g == k] = m.predict_proba(X[g == k])[:, 1]
                pos, neg = score[y == 1], score[y == 0]
                rows.append({"variant": variant, "baseline": baseline, "inputs": label, "lead_days": lead, "events": len(pos), "healthy_weeks": len(neg),
                             "auc": roc_auc_score(y, score), "share_above_healthy_q80": float((pos > np.quantile(neg, .8)).mean()),
                             "share_above_healthy_q95": float((pos > np.quantile(neg, .95)).mean())})
    pd.DataFrame(rows).to_csv(out / f"windows_{variant}.csv", index=False)
    print("windows done", flush=True)


def main(variant):
    out = C.out_dir("audit")
    windows(variant)
    data = inputs(variant)
    meta = C.meta(variant)
    rows = [summarise(variant, "current_rf", C.scores(variant, "rf"))]
    rows.append(summarise(variant, "true_health_level", [data[m["cid"]]["health"]["level"].reindex(m["times"]).to_numpy("float32") for m in meta]))
    for name, parts in SETS.items():
        rows.append(summarise(variant, name, scores_for(variant, data, parts)))
        pd.DataFrame(rows).to_csv(out / f"ceiling_{variant}.csv", index=False)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
