"""Combine the P03 outputs.   python phase3/src/p03_summary.py  ->  phase3/outputs/p03/summary_{classes,auc}.csv"""
import pandas as pd
import p3common as C

B = ("commissioning", "recent", "ideal")


def main():
    d = C.out_dir("p03")
    cl = pd.concat([pd.read_csv(d / f"classes_{v}_{b}.csv").assign(baseline=b) for v in "AB" for b in B])
    g = cl.groupby(["variant", "baseline", "averaging", "scope", "lead_days"])["class"].value_counts(normalize=True).unstack().fillna(0)
    g["any_above_chance_level"] = 1 - g["none"]
    g.reset_index().to_csv(d / "summary_classes.csv", index=False)
    by_type = cl.groupby(["variant", "baseline", "averaging", "scope", "lead_days", "type"])["class"].value_counts(normalize=True).unstack().fillna(0)
    by_type.reset_index().to_csv(d / "summary_classes_by_type.csv", index=False)
    auc = pd.concat([pd.read_csv(d / f"signal_auc_{v}_{b}.csv").assign(baseline=b) for v in "AB" for b in B])
    auc.to_csv(d / "summary_auc.csv", index=False)
    pd.set_option("display.width", 200)
    x = g.reset_index(); x = x[(x.variant == "A") & (x.lead_days.isin([14, 7, 3, 1])) & (x.scope == "fault_family")]
    print(x.drop(columns=["variant", "scope"]).round(3).to_string(index=False))
    a = auc[(auc.variant == "A") & (auc.lead_days == 7) & (auc.averaging == "7d")]
    a = a[((a.type == "mechanical") & a.signal.isin(["vib_level", "vib_variability"]))
          | ((a.type == "heat_transfer") & a.signal.isin(["efficiency_loss", "power_excess", "capacity_drop", "supply_warm"]))
          | ((a.type == "cooling") & a.signal.isin(["supply_warm", "indoor_warm", "capacity_drop"]))]
    print(a.pivot_table(index=["type", "signal"], columns="baseline", values="auc")[list(B)].round(3).to_string())


if __name__ == "__main__":
    main()
