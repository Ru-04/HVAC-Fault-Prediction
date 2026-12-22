"""Which faults does the final model warn early, and what did the data contain for them?  (urgent final investigation, Part 5)
   python phase3/src/limit_analysis.py  ->  phase3/outputs/precursors/bottleneck.csv, bottleneck_by_type.csv
Per evaluated fault: lead time of the original and final Random Forest (nested .5 false-alert protocol) next to the HIDDEN simulator effect size
the fault had 14 and 7 days before onset (diagnosis only)."""
import numpy as np, pandas as pd
import p3common as C
import figures as FG
from phase2 import alerts

out = C.out_dir("precursors")
rows = []
for v in "AB":
    chillers = C.fleet.load_set("development", v, "P0")
    H = pd.read_csv(out / f"hidden_effect_{v}.csv").set_index("event")
    folds = np.array([m["fold"] for m in C.meta(v)])
    for label, key in (("original", ("p06", "control__rf")), ("final", ("p06", "plus_degradation__rf"))):
        sc = FG.scores(v, *key); us = C.units(v, sc)
        cl, stats, f1 = C.alert_stats(us)
        _, chosen = C.nested(cl, stats, folds, lambda st, m: alerts.select(st, cl, f1, m, .5))
        for u, m, k in zip(us, C.meta(v), folds):
            c = chosen[int(k)]
            leads = [None] * len(u["onsets"]) if c is None else alerts.evaluate_unit(u, c[1], c[2], c[3], c[0], want_leads=True)[1]
            ev = chillers[m["cid"]]["events"]
            for o, lead in zip(u["onsets"], leads):
                t = m["times"][int(o)]
                near = ev.iloc[int(np.argmin(np.abs((ev.onset - t).dt.total_seconds().to_numpy())))]
                rows.append({"variant": v, "model": label, "event": near.event_id, "type": near["type"], "lead": np.nan if lead is None else lead, **{c_: H.loc[near.event_id, c_] for c_ in ("effect_at_14d", "effect_at_7d", "degradation_lead_days", "shape")}})
t = pd.DataFrame(rows); t["detected"] = t.lead.notna(); t["early7"] = t.lead >= 7
t["effect14_band"] = pd.cut(t.effect_at_14d, [-1, .05, .15, .30, 2], labels=["<.05", ".05-.15", ".15-.30", ">.30"])
t.to_csv(out / "bottleneck.csv", index=False)
pd.set_option("display.width", 220)
g = t.groupby(["variant", "model", "effect14_band"], observed=True).agg(faults=("event", "size"), detected=("detected", "mean"), early7=("early7", "mean")).round(2)
print(g.to_string())
bt = t.groupby(["variant", "model", "type"]).agg(faults=("event", "size"), detected=("detected", "mean"), early7=("early7", "mean"), missed_early=("early7", lambda x: int((~x).sum()))).round(2)
bt.to_csv(out / "bottleneck_by_type.csv"); print(bt.to_string())
f = t[t.model == "final"]
print("share of final-model missed-early faults by type:", f[~f.early7].groupby(["variant", "type"]).size().unstack().apply(lambda r: (r / r.sum()).round(2), axis=1).to_dict("index"))
print("correlation of hidden effect at 14 d with final-model lead (detected only):", f[f.detected].groupby("variant").apply(lambda d: d.effect_at_14d.corr(d.lead)).round(2).to_dict())
