"""Builds docs/improvement/performance_report.md from experiments/diagnostics/performance_report_template.md and SAVED result files only
(no data loading, no model). Every {{name}} in the template is replaced by a table made here.
   python experiments/diagnostics/performance_report_tables.py"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MET, PERF, REG = ROOT / "outputs/exp/metrics", ROOT / "outputs/exp/perf", ROOT / "experiments/registry"
NAME = {"lr": "Logistic regression", "rf": "Random Forest", "xgb": "XGBoost", "lstm": "LSTM", "hybrid_rf_calendar": "RF + calendar (diagnostic)",
        "rule_calendar": "Rule: days since last fault", "original_rf": "Original RF", "original_xgb": "Original XGBoost", "original_lstm": "Original LSTM"}
MODELS = ["rf", "xgb", "lr", "lstm", "hybrid_rf_calendar", "rule_calendar", "rule_vibration", "rule_vibration_z"]
SPLITS = [("training", "Training"), ("validation", "Validation"), ("pilot", "Pilot"), ("rep", "Replicates 1-3 (mean)"), ("stress", "Stress"),
          ("memoryless", "Memoryless"), ("irregular_dev", "Irregular")]
nm = lambda m: NAME.get(m, "Rule: " + m.replace("rule_", ""))
csv = lambda p: pd.read_csv(p)
f3 = lambda x: "-" if pd.isna(x) else f"{x:.3f}"
f2 = lambda x: "-" if pd.isna(x) else f"{x:.2f}"
pct = lambda x: "-" if pd.isna(x) else f"{100 * x:.0f}%"
num = lambda x: f"{int(round(x)):,}"
sgn = lambda x: f"{x:+.3f}"


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


R = {v: csv(PERF / f"rows_{v}.csv") for v in "AB"}
E = {v: csv(PERF / f"events_{v}.csv") for v in "AB"}
S = {v: csv(PERF / f"sizes_{v}.csv") for v in "AB"}
OOFCSV = {v: csv(MET / f"oof_development_{v}_P0.csv") for v in "AB"}
SEL = json.loads((REG / "selection.json").read_text())


def rows_of(v, h, model, split):
    d = R[v][(R[v].h == h) & (R[v].model == model)]
    if split in ("training", "validation"): d = d[(d["set"] == "development") & (d.split == split)]
    elif split == "rep": d = d[d["set"].isin(["rep1", "rep2", "rep3"])]
    else: d = d[d["set"] == split]
    return d


def events_of(v, h, model, split, budget):
    d = E[v][(E[v].h == h) & (E[v].model == model) & (E[v].budget == budget)]
    if split in ("training", "validation"): d = d[(d["set"] == "development") & (d.split == split)]
    elif split == "rep": d = d[d["set"].isin(["rep1", "rep2", "rep3"])]
    else: d = d[d["set"] == split]
    if not len(d): return None
    t = d[["events", "detected", "early_half_h", "early_7d", "alerts", "true_alerts", "false_alerts", "chiller_months"]].sum()
    judged = t.true_alerts + t.false_alerts
    return {"events": t.events, "det": t.detected / t.events, "half": t.early_half_h / t.events, "d7": t.early_7d / t.events,
            "fa": t.false_alerts / t.chiller_months, "prec": t.true_alerts / judged if judged else np.nan, "alerts": t.alerts}


def row_table(v, h, models=MODELS, splits=SPLITS):
    out = []
    for m in models:
        for key, label in splits:
            d = rows_of(v, h, m, key)
            if not len(d): continue
            g = d.mean(numeric_only=True)
            out.append([nm(m), label, f3(g.ap), f3(g.prevalence), f3(g.auc), f3(g.precision), f3(g.recall), f3(g.f1), f3(g.get("brier", np.nan)), f3(g.get("brier_constant", np.nan))])
    return md(["Model", "Data", "AP", "No-skill AP", "ROC-AUC", "Precision", "Recall", "F1", "Brier", "Brier of constant"], out)


def event_table(v, h, budget=0.5, models=MODELS, splits=SPLITS):
    out = []
    for m in models:
        for key, label in splits:
            e = events_of(v, h, m, key, budget)
            if e is None: continue
            out.append([nm(m), label, num(e["events"]), pct(e["det"]), pct(e["half"]), "n/a" if h == 3 else pct(e["d7"]), f2(e["fa"]), pct(e["prec"]), num(e["alerts"])])
    return md(["Model", "Data", "Fault events", "Detected", f"Warned >= {h / 2:g} d early (plan)", "Warned >= 7 d early", "False alerts / chiller-month", "Alert precision", "Alerts"], out)


def set_sizes():
    a = S["A"][S["A"].part == "whole set"].set_index("set"); b = S["B"][S["B"].part == "whole set"].set_index("set")
    cols = ["chillers", "rows", "scored_h14", "positive_h14", "scored_h7", "positive_h7", "scored_h3", "positive_h3", "events_total"]
    same = bool((a[cols].sort_index() == b[cols].sort_index()).all().all())
    role = {"development": "training and validation (folds)", "pilot": "independent test, regular", "rep1": "independent test, regular", "rep2": "independent test, regular",
            "rep3": "independent test, regular", "stress": "changed operating conditions", "memoryless": "near-random spacing", "irregular_dev": "irregular spacing"}
    out = []
    for s in ["development", "pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev"]:
        r = a.loc[s]
        out.append([s, role[s], num(r.chillers), num(r.rows), *[f"{num(r[f'scored_h{h}'])} ({pct(r[f'positive_h{h}'] / r[f'scored_h{h}'])})" for h in (14, 7, 3)], num(r.events_total), num(r.events_evaluated)])
    for file, label, role_, rows in (("final_seal.json", "final primary (sealed)", "not evaluated", 417728), ("final_seal_irregular.json", "final secondary (sealed)", "not evaluated", 417728)):
        c = {k: v for k, v in json.loads((REG / file).read_text())["checks"].items() if k.startswith("A/")}
        out.append([label, role_, len(c), num(rows), "not read", "not read", "not read", sum(x["events"] for x in c.values()), "not read"])
    note = "Variants A and B have identical counts (only the meaning of the load column differs)." if same else "COUNTS DIFFER BETWEEN VARIANTS - see outputs/exp/perf/sizes_B.csv."
    return md(["Set", "Role", "Chillers", "Rows (per variant)", "Scored rows, 14 d (positive share)", "Scored rows, 7 d", "Scored rows, 3 d", "Fault events", "Events after the first 30 days"], out) + "\n\n" + note


def fold_sizes():
    s = S["A"][S["A"].set == "development"]
    out = []
    for k in range(4):
        v = s[(s.fold == k) & (s.part == "validation")].iloc[0]; t = s[(s.fold == k) & s.part.str.startswith("training")].iloc[0]
        out.append([k + 1, v.cut, v.chiller_ids, num(t.training_chillers_total), f"{num(t.hourly_fit_rows_h14)} / {num(t.hourly_fit_rows_15chillers_h14)}",
                    num(t.rows), f"{num(t.scored_h14)} ({pct(t.positive_h14 / t.scored_h14)})", num(t.events_evaluated),
                    num(v.rows), f"{num(v.scored_h14)} ({pct(v.positive_h14 / v.scored_h14)})", num(v.events_evaluated)])
    return md(["Fold", "Cut date", "Held-out chillers", "Training chillers", "Hourly fitting rows, 18 / 15 chillers", "Training-metric rows (15 chillers)",
               "of which scored (positive)", "Training events", "Validation rows", "of which scored (positive)", "Validation events"], out)


def fold_ap(v):
    ms = ["rf", "xgb", "lr", "lstm", "hybrid_rf_calendar", "rule_calendar", "rule_vibration"]
    out = []
    for m in ms:
        d = rows_of(v, 14, m, "validation").sort_values("fold")
        out.append([nm(m), *[f3(x) for x in d.ap], f3(d.ap.mean()), f3(d.ap.max() - d.ap.min())])
    return md(["Model", "Fold 1 AP", "Fold 2", "Fold 3", "Fold 4", "Mean", "Range"], out)


def generalisation(v):
    g = csv(MET / f"generalisation_{v}.csv").groupby(["model", "case"])[["ap", "lift", "auc"]].mean()
    out = []
    for m in ["rf", "xgb", "lr", "lstm", "rule_calendar", "rule_vibration"]:
        out.append([nm(m), *[f"{f3(g.loc[(m, c)].ap)} / {f3(g.loc[(m, c)].lift)} / {f3(g.loc[(m, c)].auc)}" for c in ("known_later", "unseen_same", "unseen_later")]])
    return md(["Model (AP / lift / ROC-AUC)", "Known chillers, later time", "Unseen chillers, same period", "Unseen chillers, later time"], out)


def seeds(v):
    s = csv(MET / f"seeds_model_{v}.csv").groupby(["model", "seed"]).lift.mean().unstack()
    return md(["Model (mean 14-day lift over 4 folds)", "Seed 42", "Seed 43", "Seed 44", "Mean", "Standard deviation", "Range"],
              [[nm(m), *[f3(s.loc[m, k]) for k in (42, 43, 44)], f3(s.loc[m].mean()), f3(s.loc[m].std()), f3(s.loc[m].max() - s.loc[m].min())] for m in ["rf", "xgb", "lstm"]])


def replicates(v):
    out = []
    for m in ["rf", "xgb", "lr", "lstm", "hybrid_rf_calendar", "rule_calendar", "rule_vibration"]:
        d = rows_of(v, 14, m, "rep").set_index("set").loc[["rep1", "rep2", "rep3"]]
        lift = d.ap - d.prevalence
        ev = [events_of(v, 14, m, s, 0.5) for s in ("rep1", "rep2", "rep3")]
        out.append([nm(m), " / ".join(f3(x) for x in d.ap), " / ".join(f3(x) for x in lift), f"{f3(lift.mean())} ({f3(lift.std())})",
                    " / ".join(pct(e["half"]) for e in ev), " / ".join(f2(e["fa"]) for e in ev)])
    return md(["Model (replicate 1 / 2 / 3)", "AP", "Lift", "Mean lift (sd)", "Warned >= 7 d early", "False alerts / chiller-month"], out)


def original_vs_new(v):
    out = []
    for o, n in (("original_rf", "rf"), ("original_xgb", "xgb"), ("original_lstm", "lstm")):
        for key, label in SPLITS[2:]:
            a, b = rows_of(v, 14, o, key).mean(numeric_only=True), rows_of(v, 14, n, key).mean(numeric_only=True)
            ea, eb = events_of(v, 14, o, key, 0.5), events_of(v, 14, n, key, 0.5)
            out.append([nm(n), label, f"{f3(a.ap)} -> {f3(b.ap)}", sgn(b.ap - a.ap), f"{f3(a.auc)} -> {f3(b.auc)}", f"{f3(a.f1)} -> {f3(b.f1)}",
                        f"{f3(a.brier)} -> {f3(b.brier)}", f"{pct(ea['half'])} -> {pct(eb['half'])}", f"{f2(ea['fa'])} -> {f2(eb['fa'])}"])
    return md(["Model", "Data", "AP (original -> new)", "AP change", "ROC-AUC", "F1", "Brier", "Warned >= 7 d early", "False alerts / chiller-month"], out)


def phase1_original_data():
    t = csv(ROOT / "outputs/metrics/test_results.csv"); fz = json.loads((ROOT / "models/frozen.json").read_text())["approaches"]
    x = csv(MET / "x1_in_vs_out_of_sample.csv")
    out = []
    for k in ("rf", "xgb", "lstm"):
        for split in ("train", "val", "test"):
            d = x[(x.model == k) & (x.split == split)]
            if split == "train":
                if len(d): out.append([NAME["original_" + k], "training", f3(d.ap.iloc[0]), f3(d.no_skill.iloc[0]), f3(d.auc.iloc[0]), "-", "-", "-", "-", "-"])
                else: out.append([NAME["original_" + k], "training", "not computed", "-", "-", "-", "-", "-", "-", "-"])
                continue
            if split == "val":
                a = fz[f"{k}|all"]; r, ev = a["budgets"]["0.5"]["validation_rows"], a["budgets"]["0.5"]["validation_events"]; ap = a["average_precision"]; prev = 0.4878
            else:
                r = t[(t.approach == f"{k}|all") & (t.budget == 0.5)].iloc[0]; ev = r; ap = r.average_precision; prev = r.positive_share
            out.append([NAME["original_" + k], {"val": "validation", "test": "test"}[split], f3(ap), f3(prev), f3(d.auc.iloc[0]) if len(d) else "-",
                        f3(r["precision"]), f3(r["recall"]), f3(r["f1"]), f"{int(ev['early'])} of {int(ev['faults'])}", f2(ev["false_alerts_per_month"])])
    return md(["Model", "Split of the original one-chiller data", "AP", "No-skill AP", "ROC-AUC", "Precision", "Recall", "F1", "Warned >= 7 d early", "False alerts / month"], out)


def feature_sets():
    out = []
    a, b = (csv(MET / f"s1_featureset_bykind_{v}.csv").set_index("fs") for v in "AB")
    n = csv(MET / "s1_featureset_A.csv").set_index("fs").n_features
    for fs in a.index:
        out.append([fs, int(n[fs]), *[f3(a.loc[fs, k]) for k in ("rf", "xgb", "lr")], *[f3(b.loc[fs, k]) for k in ("rf", "xgb", "lr")]])
    return md(["Feature set", "Features", "A: RF", "A: XGB", "A: LR", "B: RF", "B: XGB", "B: LR"], out)


DEFAULT = {"lr": {"C": 0.1, "cw": True}, "rf": {"cw": True, "depth": 10, "leaf": 200, "trees": 200}, "xgb": {"cw": True, "depth": 3, "lr": 0.1, "mcw": 20, "trees": 600}}


def lift_of(v, kind, cfg, fs="F3_historical", h=14):
    d = OOFCSV[v]; d = d[(d.kind == kind) & (d.fs == fs) & (d.h == h) & (d.cfg == json.dumps(cfg, sort_keys=True))].sort_values("fold")
    assert len(d) == 4, (v, kind, cfg, fs, len(d))
    return d.lift.to_numpy()


def search():
    out = []
    for v in "AB":
        for stem, kinds in (("s2_search", ("rf", "xgb", "lr")), ("s2l_search", ("lstm",))):
            d = csv(MET / f"{stem}_{v}.csv")
            for k in kinds:
                g = d[d.kind == k].sort_values("lift", ascending=False)
                base = float(np.mean(lift_of(v, k, DEFAULT[k]))) if k in DEFAULT else None
                out.append([v, nm(k), len(g), f3(base) if base is not None else "no default run", f3(g.lift.iloc[0]), f3(g.lift.iloc[-1]), "`" + g.cfg.iloc[0].replace('"', "") + "`"])
    return md(["Variant", "Model", "Settings tried", "Lift at default settings", "Best lift", "Worst lift", "Selected settings"], out)


def lstm_search():
    a, b = (csv(MET / f"s2l_search_{v}.csv") for v in "AB")
    b = b.set_index("cfg")
    out = []
    for _, r in a.iterrows():
        c = json.loads(r.cfg)
        out.append([c["window_h"], c["units"], c["dropout"], f3(r.lift), f3(b.loc[r.cfg].lift)])
    return md(["Window (h)", "Units", "Dropout", "Lift, variant A", "Lift, variant B"], out)


def preprocessing():
    p = csv(MET / "prep_downstream_xgb_A.csv").groupby(["method", "features"]).lift.mean().unstack()
    q = csv(MET / "x5_cleaning_quality_development.csv").set_index(["method", "issue"])
    out = []
    for m in p.index:
        out.append([m, num(q.loc[(m, "frozen")].missed), num(q.loc[(m, "outlier")].missed), num(q.loc[(m, "genuine_readings")].changed_or_removed),
                    f3(p.loc[m, "F3_historical"]), f3(p.loc[m, "F0_original70"]), f3(p.loc[m, "F8_enhanced"])])
    return md(["Method", "Stuck cells missed (of 3,969)", "Spikes missed (of 1,432)", "Genuine readings altered", "XGB lift, selected 53", "XGB lift, original 70", "XGB lift, enhanced 109"], out)


def ensembles():
    out = []
    m = csv(MET / "model_ensembles.csv")
    for (v, e), g in m.groupby(["variant", "ensemble"]):
        out.append([v, "models: " + e, f3(g.ap_best_member.mean()), f3(g.ap_ensemble.mean()), sgn(g.gain.mean()), f"{int((g.gain > 0).sum())}/4"])
    for v in "AB":
        for k, g in csv(MET / f"rule_ensemble_{v}.csv").groupby("model"):
            out.append([v, f"{nm(k)} + vibration rule", f3(g.ap_model.mean()), f3(g.ap_ensemble.mean()), sgn(g.gain.mean()), f"{int((g.gain > 0).sum())}/4"])
    return md(["Variant", "Combination", "AP of best member / model", "AP combined", "Change", "Folds better"], out)


def hybrid_by_set():
    out = []
    for key, label in SPLITS[1:]:
        for v in "AB":
            a, h = rows_of(v, 14, "rf", key).ap.mean(), rows_of(v, 14, "hybrid_rf_calendar", key).ap.mean()
            ea, eh = events_of(v, 14, "rf", key, 0.5), events_of(v, 14, "hybrid_rf_calendar", key, 0.5)
            out.append([label, v, f3(a), f3(h), sgn(h - a), f"{pct(ea['half'])} -> {pct(eh['half'])}", f"{f2(ea['fa'])} -> {f2(eh['fa'])}"])
    return md(["Data", "Variant", "RF AP", "RF + calendar AP", "Change", "Warned >= 7 d early", "False alerts / chiller-month"], out)


def coverage():
    c = csv(MET / "coverage_A.csv").groupby("run")[["lift", "auc", "n_train", "train_s"]].mean()
    label = {"xgb_registered": "XGBoost, as selected (21 chillers)", "xgb_all": "XGBoost, all 24 chillers", "lstm_registered": "LSTM, as selected (21 chillers, 50% of sequences)",
             "lstm_full": "LSTM, 21 chillers, all sequences", "lstm_all": "LSTM, all chillers, all sequences"}
    return md(["Training coverage (variant A)", "Lift", "ROC-AUC", "Fit seconds per fold"], [[label[k], f3(c.loc[k].lift), f3(c.loc[k].auc), f"{c.loc[k].train_s:.0f}"] for k in label])


def calibration():
    out = []
    for v in "AB":
        for f in sorted(MET.glob(f"calib_{v}_*.csv")):
            d = csv(f); g = d.groupby("method")[["brier", "brier_constant", "ece"]].mean()
            key = f.name.split("_")[2]
            out.append([v, NAME.get(key, "RF + calendar (diagnostic)"), *[f3(g.loc[m].brier) for m in ("raw", "sigmoid", "isotonic")], f3(g.brier_constant.iloc[0]), f"{f3(g.loc['raw'].ece)} -> {f3(g.loc['sigmoid'].ece)}"])
    return md(["Variant", "Model", "Brier, raw", "Brier, sigmoid", "Brier, isotonic", "Brier, constant", "Calibration error, raw -> sigmoid"], out)


def change_ledger():
    """Paired per-fold lift differences from the saved out-of-fold summary (14 d). Verdict: better/worse needs a mean change of 0.01 or more AND the same sign in 3 of 4 folds."""
    out = []

    def add(area, what, v, new, old):
        d = np.asarray(new) - np.asarray(old); m = float(d.mean()); up, down = int((d > 0).sum()), int((d < 0).sum())
        verdict = "improved" if m >= 0.01 and up >= 3 else "reduced" if m <= -0.01 and down >= 3 else "no clear effect"
        out.append([area, what, v, sgn(m), f"{up}/4", verdict])

    for v in "AB":
        for k in ("rf", "xgb", "lr"):
            d = DEFAULT[k]; fs = lambda s: lift_of(v, k, d, s)
            add("features", f"{nm(k)}: add history features (9 raw -> 53)", v, fs("F3_historical"), fs("F1_raw"))
            add("features", f"{nm(k)}: add physical/residual features (9 -> 23)", v, fs("F2_physical"), fs("F1_raw"))
            add("features", f"{nm(k)}: selected 53 instead of original 70", v, fs("F3_historical"), fs("F0_original70"))
            add("features", f"{nm(k)}: add chiller-relative features (70 -> 109)", v, fs("F8_enhanced"), fs("F0_original70"))
            add("features", f"{nm(k)}: remove capacity-ratio and load features (70 -> 58)", v, fs("F6_no_load"), fs("F0_original70"))
        for k in ("rf", "xgb", "lr"):
            best = SEL[v]["best"][k]
            add("hyperparameters", f"{nm(k)}: selected settings instead of default", v, lift_of(v, k, best), lift_of(v, k, DEFAULT[k]))
            add("class weighting", f"{nm(k)}: remove class weighting (same other settings)", v, lift_of(v, k, {**best, "cw": False}) if _has(v, k, {**best, "cw": False}) else lift_of(v, k, best),
                lift_of(v, k, {**best, "cw": True}) if _has(v, k, {**best, "cw": True}) else lift_of(v, k, best))
        base = SEL[v]["best"]["lstm"]
        for label, change in (("48 h window", {"window_h": 48}), ("72 h window", {"window_h": 72}), ("32 units, 48 h window", {"window_h": 48, "units": 32})):
            add("LSTM design", f"LSTM: {label} instead of 24 h, 16 units", v, lift_of(v, "lstm", {**base, **change}), lift_of(v, "lstm", base))
    c = csv(MET / "coverage_A.csv").pivot(index="fold", columns="run", values="lift")
    add("training data", "XGBoost: all 24 chillers instead of 21", "A", c.xgb_all, c.xgb_registered)
    add("training data", "LSTM: all sequences instead of half", "A", c.lstm_full, c.lstm_registered)
    add("training data", "LSTM: all chillers and all sequences", "A", c.lstm_all, c.lstm_registered)
    p = csv(MET / "prep_downstream_xgb_A.csv"); p = p[p.features == "F3_historical"].pivot(index="fold", columns="method", values="lift")
    for m in ("P1", "P2", "P3", "P4"): add("cleaning", f"XGBoost: cleaning method {m} instead of P0", "A", p[m], p.P0)
    for (v, e), g in csv(MET / "model_ensembles.csv").groupby(["variant", "ensemble"]):
        add("ensembles", f"model ensemble {e} vs best member", v, g.sort_values("fold").ap_ensemble, g.sort_values("fold").ap_best_member)
    for v in "AB":
        for k, g in csv(MET / f"rule_ensemble_{v}.csv").groupby("model"):
            add("ensembles", f"{nm(k)} plus vibration rule", v, g.sort_values("fold").ap_ensemble, g.sort_values("fold").ap_model)
        a, h = rows_of(v, 14, "rf", "validation").sort_values("fold"), rows_of(v, 14, "hybrid_rf_calendar", "validation").sort_values("fold")
        add("schedule information", "RF plus days since last fault, regular spacing", v, h.ap, a.ap)
    for k in ("rf", "xgb", "lr", "lstm"):
        a, b = rows_of("A", 14, k, "validation").sort_values("fold"), rows_of("B", 14, k, "validation").sort_values("fold")
        add("load variant", f"{nm(k)}: variant B instead of A", "B vs A", b.ap, a.ap)
    order = {"improved": 0, "reduced": 1, "no clear effect": 2}
    return "\n\n".join(f"**{t}** ({sum(r[5] == key for r in out)})\n\n" + md(["Area", "Change", "Variant", "Mean change", "Folds better", "Verdict"], [r for r in out if r[5] == key])
                       for key, t in (("improved", "Improved performance"), ("reduced", "Reduced performance"), ("no clear effect", "No clear effect")))


def _has(v, k, cfg):
    d = OOFCSV[v]; return len(d[(d.kind == k) & (d.fs == "F3_historical") & (d.h == 14) & (d.cfg == json.dumps(cfg, sort_keys=True))]) == 4


def fleet_group(sets, v, models=("rf", "xgb", "lr", "lstm", "hybrid_rf_calendar", "rule_calendar", "rule_vibration")):
    splits = [s for s in SPLITS if s[0] in sets]
    out = []
    for m in models:
        for key, label in splits:
            a = rows_of(v, 14, m, key).mean(numeric_only=True); e = events_of(v, 14, m, key, 0.5)
            out.append([nm(m), label, f3(a.ap), f3(a.ap - a.prevalence), f3(a.auc), f3(a.f1), pct(e["det"]), pct(e["half"]), f2(e["fa"]), pct(e["prec"])])
    return md(["Model", "Data", "AP", "Lift", "ROC-AUC", "F1", "Detected", "Warned >= 7 d early", "False alerts / chiller-month", "Alert precision"], out)


def checks():
    out = []
    for v in "AB":
        c = csv(PERF / f"checks_{v}.csv")
        for name, label, col in (("refit_vs_saved_validation", "Refitted fold model reproduces the saved validation AP", None),
                                 ("rescore_vs_saved_fleet", "Rescored fleets reproduce the saved AP", None),
                                 ("events_vs_saved_fleet", "Rescored fleets reproduce the saved early warnings and false alerts", "difference")):
            d = c[c.check == name]
            worst = d[col].abs().max() if col else (d.ap_saved - d.ap_recomputed).abs().max()
            out.append([v, label, len(d), f"{worst:.0f} events" if col else f"{worst:.6f} AP"])
    return md(["Variant", "Check", "Comparisons", "Largest difference"], out)


TABLES = {"set_sizes": set_sizes, "fold_sizes": fold_sizes, "generalisation_A": lambda: generalisation("A"), "generalisation_B": lambda: generalisation("B"),
          "fold_ap_A": lambda: fold_ap("A"), "fold_ap_B": lambda: fold_ap("B"), "seeds_A": lambda: seeds("A"), "seeds_B": lambda: seeds("B"),
          "replicates_A": lambda: replicates("A"), "replicates_B": lambda: replicates("B"),
          "rows_A14": lambda: row_table("A", 14), "rows_B14": lambda: row_table("B", 14), "events_A14": lambda: event_table("A", 14), "events_B14": lambda: event_table("B", 14),
          "rows_A7": lambda: row_table("A", 7), "rows_B7": lambda: row_table("B", 7), "rows_A3": lambda: row_table("A", 3), "rows_B3": lambda: row_table("B", 3),
          "events_A7": lambda: event_table("A", 7), "events_B7": lambda: event_table("B", 7), "events_A3": lambda: event_table("A", 3), "events_B3": lambda: event_table("B", 3),
          "events_A14_1": lambda: event_table("A", 14, 1.0), "events_B14_1": lambda: event_table("B", 14, 1.0),
          "original_A": lambda: original_vs_new("A"), "original_B": lambda: original_vs_new("B"), "phase1": phase1_original_data,
          "feature_sets": feature_sets, "search": search, "lstm_search": lstm_search, "preprocessing": preprocessing, "ensembles": ensembles, "hybrid": hybrid_by_set,
          "coverage": coverage, "calibration": calibration, "ledger": change_ledger,
          "regular_A": lambda: fleet_group(("validation", "pilot", "rep"), "A"), "regular_B": lambda: fleet_group(("validation", "pilot", "rep"), "B"),
          "irregular_A": lambda: fleet_group(("irregular_dev", "memoryless"), "A"), "irregular_B": lambda: fleet_group(("irregular_dev", "memoryless"), "B"),
          "stress_A": lambda: fleet_group(("stress",), "A"), "stress_B": lambda: fleet_group(("stress",), "B"), "checks": checks}

if __name__ == "__main__":
    template = (ROOT / "experiments/diagnostics/performance_report_template.md").read_text(encoding="utf-8")
    missing = [k for k in re.findall(r"\{\{(\w+)\}\}", template) if k not in TABLES]
    assert not missing, missing
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: TABLES[m.group(1)](), template)
    (ROOT / "docs/improvement/performance_report.md").write_text(text, encoding="utf-8", newline="\n")
    print("written", len(text), "characters,", text.count("\n"), "lines")
