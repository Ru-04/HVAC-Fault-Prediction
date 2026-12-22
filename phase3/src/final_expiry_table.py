"""Seed-42 and 5-seed results of the 14-day and 7-day alert expiry for the original and final forests -> phase3/outputs/report/final_expiry.csv"""
import pandas as pd
import p3common as C
rows = []
for v in "AB":
    t = pd.read_csv(C.OUT / "p16" / f"seeds_{v}.csv")
    for (system, rule), g in t.groupby(["system", "rule"]):
        m = g.drop(columns=["variant", "system", "seed", "rule"])
        r = {"variant": v, "system": system, "expiry_days": 14 if rule == "absolute" else 7}
        r.update({f"{c}_seed42": g[g.seed == 42][c].iloc[0] for c in m.columns}); r.update({f"{c}_mean5": m[c].mean() for c in m.columns}); r.update({f"{c}_sd5": m[c].std() for c in m.columns})
        rows.append(r)
d = pd.DataFrame(rows); d.to_csv(C.OUT / "report" / "final_expiry.csv", index=False)
print(d[["variant", "system", "expiry_days", "early7_share_seed42", "early7_share_mean5", "early7_share_sd5", "alert_precision_mean5", "fa_per_chiller_month_mean5", "time_in_alert_mean5"]].round(3).to_string(index=False))
