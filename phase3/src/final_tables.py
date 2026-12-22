"""Final comparison tables: original (Phase 2 selected) Random Forest versus the final Random Forest, same folds, same nested alert protocol.
   python phase3/src/final_tables.py  ->  phase3/outputs/report/final_{comparison,families,lead_distribution,chillers,seeds}.csv
All figures are development out-of-fold results at 0.5 false alerts per chiller-month, alert settings chosen on three folds and applied to the fourth."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
import p3common as C
import p3run
import figures as FG
from phase2 import alerts

OUT = C.out_dir("report")
CONTROL = ("p06", "control__rf"); FINAL = ("p06", "plus_degradation__rf")
LABEL = {CONTROL: "original Random Forest (Phase 2 frozen)", FINAL: "final Random Forest (+ degradation features)"}


def seed_table():
    rows = []
    for v in "AB":
        n = pd.read_csv(C.OUT / "noise" / f"results_{v}.csv"); n = n[(n.budget == .5) & n.name.str.endswith("__rf")]
        n = n.assign(system=LABEL[CONTROL], seed=n.name.str.extract(r"seed(\d+)")[0].astype(int))
        s = pd.read_csv(C.OUT / "seeds" / f"results_{v}.csv"); s = s[(s.budget == .5) & s.name.str.startswith("plus_degradation__rf@")]
        p = pd.read_csv(C.OUT / "p20" / f"results_{v}.csv"); p = p[(p.budget == .5) & (p.name == "plus_degradation__rf")].drop_duplicates("name", keep="last").assign(seed=42)
        f = pd.concat([p, s.assign(seed=s.name.str.extract(r"seed(\d+)")[0].astype(int))]).assign(system=LABEL[FINAL])
        rows.append(pd.concat([n, f]).assign(variant=v))
    t = pd.concat(rows)
    t = t[["variant", "system", "seed", "ap", "early7_share", "detected_share", "alert_precision", "fa_per_chiller_month", "time_in_alert", "median_lead_days"]]
    t.to_csv(OUT / "final_seeds.csv", index=False)
    return t


def best_case(variant, sc):
    rs = C.rows(variant, sc)
    y = np.concatenate([r[0] for r in rs]); s = np.concatenate([r[1] for r in rs])
    pr, rc, _ = precision_recall_curve(y, s)
    return {"recall_at_precision_80": float(rc[pr >= .8].max()) if (pr >= .8).any() else 0.0, "precision_at_recall_60": float(pr[rc >= .6].max()) if (rc >= .6).any() else 0.0}


def alert_duration(variant, sc):
    folds = np.array([m["fold"] for m in C.meta(variant)])
    us = C.units(variant, sc)
    cl, stats, f1 = C.alert_stats(us)
    _, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, .5))
    rows = np.zeros(2)
    for u, k in zip(us, folds):
        c = chosen[int(k)]
        if c is not None:
            r = alerts.evaluate_unit(u, c[1], c[2], c[3], c[0])
            rows += [r[alerts.STAT.index("alert_rows")], r[alerts.STAT.index("alerts")]]
    return rows[0] / max(rows[1], 1) / 4.0      # hours per alert


def main():
    seeds = seed_table()
    comp, fam, lead, chill = [], [], [], []
    iv = pd.read_csv(OUT / "intervals.csv")
    for v in "AB":
        res = pd.read_csv(C.OUT / "p20" / f"results_{v}.csv"); res = res[res.budget == .5].drop_duplicates("name", keep="last").set_index("name")
        for key in (CONTROL, FINAL):
            sc = FG.scores(v, *key)
            r = res.loc[key[1]]
            ci = iv[(iv.source == key[0]) & (iv.name == key[1]) & (iv.variant == v) & (iv.budget == .5)].iloc[0]
            sd = seeds[(seeds.variant == v) & (seeds.system == LABEL[key])]
            comp.append({"variant": v, "system": LABEL[key], "ap": r.ap, "ap_ci": f"[{ci.ap_lo:.3f}, {ci.ap_hi:.3f}]", "ap_5seed_mean": sd.ap.mean(), "ap_5seed_sd": sd.ap.std(),
                         "ts_precision_f1_point": r.precision, "ts_recall_f1_point": r.recall, "faults": int(r.faults), "detected_share": r.detected_share,
                         "detected_ci": f"[{ci.detected_share_lo:.2f}, {ci.detected_share_hi:.2f}]", "early7_share": r.early7_share, "early7_ci": f"[{ci.early_share_lo:.2f}, {ci.early_share_hi:.2f}]",
                         "early7_5seed_mean": sd.early7_share.mean(), "early7_5seed_sd": sd.early7_share.std(), "median_lead_days": r.median_lead_days,
                         "alert_precision": r.alert_precision, "alert_precision_ci": f"[{ci.alert_precision_lo:.2f}, {ci.alert_precision_hi:.2f}]",
                         "fa_per_chiller_month": r.fa_per_chiller_month, "fa_ci": f"[{ci.fa_lo:.2f}, {ci.fa_hi:.2f}]", "time_in_alert": r.time_in_alert,
                         "alert_duration_hours": alert_duration(v, sc), "brier": r.brier_raw, **best_case(v, sc)})
            ev = FG.run(v, *key)[1]
            for fam_name, g in ev.groupby("type"):
                fam.append({"variant": v, "system": LABEL[key], "family": fam_name, "faults": len(g), "detected": float(g.lead.notna().mean()), "warned_7d": float((g.lead >= 7).mean()),
                            "median_lead_days": float(g.lead.median())})
            bins = [0, 1, 3, 5, 7, 10, 14.01]; names = ["<1 d", "1-3 d", "3-5 d", "5-7 d", "7-10 d", "10-14 d"]
            h = np.histogram(ev.lead.dropna(), bins=bins)[0] / len(ev)
            lead.append({"variant": v, "system": LABEL[key], **dict(zip(names, h)), "missed": float(ev.lead.isna().mean())})
        # per chiller
        a = [average_precision_score(y, s) if y.sum() else np.nan for y, s in C.rows(v, FG.scores(v, *CONTROL))]
        b = [average_precision_score(y, s) if y.sum() else np.nan for y, s in C.rows(v, FG.scores(v, *FINAL))]
        for m, x, y_ in zip(C.meta(v), a, b):
            chill.append({"variant": v, "chiller": m["cid"], "ap_original": x, "ap_final": y_, "difference": y_ - x})
    pd.DataFrame(comp).to_csv(OUT / "final_comparison.csv", index=False)
    pd.DataFrame(fam).to_csv(OUT / "final_families.csv", index=False)
    pd.DataFrame(lead).to_csv(OUT / "final_lead_distribution.csv", index=False)
    ch = pd.DataFrame(chill); ch.to_csv(OUT / "final_chillers.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(comp).round(3).T.to_string())
    print(pd.DataFrame(fam).round(2).to_string(index=False))
    print(pd.DataFrame(lead).round(2).to_string(index=False))
    print(ch.groupby("variant").agg(chillers=("difference", "size"), improved=("difference", lambda d: int((d > 0).sum())), median_difference=("difference", "median"), worst=("difference", "min")))
    print(seeds.groupby(["variant", "system"])[["ap", "early7_share", "detected_share", "alert_precision", "fa_per_chiller_month", "time_in_alert"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
