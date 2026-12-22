"""Apply both acceptance rules to every experiment that has results for load variants A and B.
   python phase3/src/verdicts.py  ->  phase3/outputs/verdicts.csv
Version 1 (plan.md) and version 2 (rules_v2.md) exactly as written. In version 2's ranking route "not down by more than 3 points
in both" is read in the stricter sense (it must hold in each variant). The operational route also needs the seed-43 repeat for
RF and XGBoost; a row that passes everything else is marked 'needs seed 43' until phase3/outputs/seed43/results_*.csv has it."""
import numpy as np, pandas as pd
import p3common as C

SOURCES = {"p06": "P06/P07", "p06b": "P06b", "p07b": "P07b", "p12": "P08/P12", "p13": "P13", "p14": "P14/P15", "hpo": "HPO", "p10": "P10/P11", "ensembles": "ensemble", "p20": "P22", "hist": "P07-H2"}
P06_ID = {"plus_comm": "P06", "plus_recent": "P06", "raw_recent": "P06", "plus_comm_recent": "P06", "plus_degradation": "P07", "plus_recent_degradation": "P07",
          "plus_history": "P07-H", "plus_recent_degradation_history": "P07-H", "history_only": "P07-H"}


def read(source):
    d = C.OUT / source
    pattern = {"p14": "events_{v}.csv", "hpo": "results_{v}_*.csv"}.get(source, "results_{v}.csv")
    frames = []
    for v in "AB":
        for p in sorted(d.glob(pattern.format(v=v))):
            if "threads3" not in p.name:
                frames.append(pd.read_csv(p))
    if not frames:
        return None
    t = pd.concat(frames, ignore_index=True)
    return t.drop_duplicates(["variant", "name", "budget"], keep="last")


def control_of(source, name, table):
    if source == "p10":
        return "L01__lstm"
    if source == "ensembles":
        if name.startswith("single_"):
            return None
        members = name.split("__")[0].replace("calendar_hybrid_", "").split("+")
        singles = [f"single_{m}" for m in members if f"single_{m}" in set(table.name)]
        return max(singles, key=lambda s: table[(table.name == s) & (table.budget == .5)].ap.mean())
    return f"control__{name.split('__')[1]}"


def seed43(name, variant):
    """Change in 7-day-early share of the candidate against the control, both refitted with seed 43."""
    p = C.OUT / "seed43" / f"results_{variant}.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p); t = t[t.budget == .5].set_index("name")
    kind = name.split("__")[1]
    if name not in t.index or f"control__{kind}" not in t.index:
        return None
    return float(t.loc[name].early7_share - t.loc[f"control__{kind}"].early7_share)


def judge(source, name, table):
    control = control_of(source, name, table)
    if control is None or name == control or name.startswith("control__"):
        return None
    d = {}
    for v in "AB":
        a = table[(table.variant == v) & (table.name == name)].set_index("budget")
        b = table[(table.variant == v) & (table.name == control)].set_index("budget")
        if a.empty or b.empty:
            return None
        x, y = a.loc[.5], b.loc[.5]
        d[v] = {"d_ap": x.ap - y.ap, "folds_up": int(sum(x[f"ap_fold{k}"] > y[f"ap_fold{k}"] for k in C.FOLDS)), "d_early": x.early7_share - y.early7_share,
                "d_early_budgets": float(np.mean([a.loc[q].early7_share - b.loc[q].early7_share for q in (.25, .5, 1.0)])), "d_detected": x.detected_share - y.detected_share,
                "fa": x.fa_per_chiller_month, "d_time": x.time_in_alert - y.time_in_alert, "d_alert_precision": x.alert_precision - y.alert_precision,
                "ap": x.ap, "early": x.early7_share}
    v1 = all(d[v]["d_ap"] >= .01 and d[v]["folds_up"] >= 3 for v in "AB") and not all(d[v]["d_early"] < -.03 for v in "AB")
    gates = all(d[v]["fa"] <= .55 and d[v]["d_time"] <= .05 and d[v]["d_alert_precision"] >= -.05 for v in "AB")
    rank_each = {v: d[v]["d_ap"] >= .01 and d[v]["folds_up"] >= 3 and d[v]["d_early"] >= -.03 for v in "AB"}
    operational = all(d[v]["d_early"] >= .05 and d[v]["d_early_budgets"] >= 0 and d[v]["d_ap"] >= -.01 for v in "AB")
    tree = name.split("__")[-1] in ("rf", "xgb") and source != "ensembles"
    repeat = None
    if operational and tree:
        r = [seed43(name, v) for v in "AB"]
        repeat = None if None in r else all(x >= .03 for x in r)
    promising = all(d[v]["d_early"] >= .03 for v in "AB") or (max(d[v]["d_early"] for v in "AB") >= .05 and min(d[v]["d_early"] for v in "AB") >= 0) or sum(rank_each.values()) == 1
    if not gates:
        v2, why = "rejected", "gate failed (false alerts, time in alert or alert precision)"
    elif all(rank_each.values()):
        v2, why = "accepted", "ranking route"
    elif operational and (not tree or repeat):
        v2, why = "accepted", "operational route"
    elif operational and repeat is None:
        v2, why = "needs seed 43", "operational route pending the repeat"
    elif promising:
        v2, why = "promising", "partial evidence"
    else:
        v2, why = "rejected", "neither route"
    change = name.split("__")[0]
    return {"source": source, "experiment": P06_ID.get(change, SOURCES[source]) if source == "p06" else SOURCES[source], "change": change,
            "model": name.split("__")[-1] if source != "ensembles" else name.split("__")[0], "name": name, "control": control,
            **{f"{k}_{v}": d[v][k] for v in "AB" for k in d[v]}, "rule_v1": "kept" if v1 else "not kept", "rule_v2": v2, "reason": why}


def main():
    rows = []
    for source in SOURCES:
        t = read(source)
        if t is None:
            continue
        for name in sorted(set(t.name)):
            r = judge(source, name, t)
            if r:
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(C.OUT / "verdicts.csv", index=False)
    print(out.groupby(["source", "rule_v2"]).size().to_string())
    cols = ["source", "change", "model", "d_ap_A", "d_ap_B", "d_early_A", "d_early_B", "rule_v1", "rule_v2"]
    print(out[out.rule_v2 != "rejected"][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
