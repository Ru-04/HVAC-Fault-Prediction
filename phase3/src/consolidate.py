"""The consolidated experiment table (brief section 26), built only from result files already written.
   python phase3/src/consolidate.py  ->  phase3/outputs/report/experiments.csv
One row per experiment, model, data variant and false-alert budget. Timestamp precision, recall and F1 are at the best-F1
threshold chosen on the other folds; the alert columns are at the operating point chosen on the other folds for that budget.
Blank cells mean the quantity was not measured for that experiment."""
import json, re
import numpy as np, pandas as pd
import p3common as C
import verdicts

BASE = ("Phase 2 set (53 features)", "up to 8 days")
FEATURES = {
    "control": BASE,
    "plus_comm": ("53 + commissioning-referenced", "8 days, first 30 days as reference"),
    "plus_recent": ("53 + deviation from own recent past", "30-day reference ending 14 days earlier"),
    "raw_recent": ("9 sensors + calendar + recent-past deviation", "30-day reference ending 14 days earlier"),
    "plus_comm_recent": ("53 + commissioning + recent-past", "30-day reference ending 14 days earlier"),
    "plus_degradation": ("53 + degradation features", "up to 14 days plus change accumulation"),
    "plus_recent_degradation": ("53 + recent-past + degradation", "up to 44 days"),
    "plus_history": ("53 + repair history", "since commissioning (event log)"),
    "plus_recent_degradation_history": ("53 + recent-past + degradation + repair history", "since commissioning"),
    "history_only": ("repair history + calendar only, no sensors", "since commissioning"),
    "w7": ("53 + 7-day reference", "7-day window, 14 days delayed"), "w14": ("53 + 14-day reference", "14-day window, 14 days delayed"),
    "w30": ("53 + 30-day reference", "30-day window, 14 days delayed"), "lag7": ("53 + reference, 7-day delay", "30-day window, 7 days delayed"),
    "lag42": ("53 + reference, 42-day delay", "30-day window, 42 days delayed"), "ew": ("53 + exponential reference", "half-life 14 days"),
    "freeze": ("53 + freezing reference", "half-life 14 days"), "refit": ("53 + refitted weather/load model", "60 days"),
    "plus_physics": ("53 + physics features", "1 hour to 14 days"), "plus_indicators": ("53 + change indicators", "up to 14 days"),
    "selected60": ("60 selected from all groups", "up to 44 days"),
    "w_episode": BASE, "w_chiller": BASE, "w_type": BASE, "w_hard": BASE,
    "family": ("fault-family columns only", "up to 8 days"), "specific_or": ("one detector per fault family", "up to 8 days"),
    "specific_max": ("one detector per fault family", "up to 8 days"),
    "anomaly_only": ("healthy-only anomaly score", "up to 8 days"), "anomaly_feature": ("53 + anomaly score", "up to 8 days"),
    "two_stage": ("anomaly screen, then classifier", "up to 8 days"), "hazard14": ("53, shared hazard model", "up to 8 days"),
    "stacked14": ("stack of 1, 3, 7, 14-day models", "up to 8 days"), "tuned": ("53, searched settings", "up to 8 days"),
    "tuned_ap": ("53, settings searched on average precision", "up to 8 days"),
    "plus_long": ("53 + 14/30-day window features (61)", "up to 30 days"), "degradation_long": ("53 + degradation + 14/30-day window features", "up to 30 days"),
    "plus_longsel": ("53 + 22 evidence-selected long-window features", "up to 14 days"), "degradation_longsel": ("53 + degradation + 22 long-window features", "up to 14 days"),
    "plus_history_basic": ("53 + days since repair, repairs so far, last fault length", "since commissioning"),
    "degradation_history_basic": ("53 + degradation + basic repair history", "since commissioning"),
    "L01": ("9 sensors", "24 hours"), "L02": ("sensors + physical residuals", "24 hours"), "L03": ("sensors + 53 features", "24 hours"),
    "L04": ("6 residuals + 4 sensors", "24 hours"), "C48": ("sensors + 53 features", "48 hours"), "D72": ("sensors + 53 features", "72 hours"),
    "E7d": ("sensors + 53 features", "7 days"), "MR": ("sensors + 53 features, three resolutions", "30 days"),
}
for n, t in {"U32": "32 units", "TWO": "two layers", "DROP": "dropout 0.3", "SLOW": "learning rate 0.001", "CLIP": "gradient clipping",
             "FOCAL": "focal loss", "EVENT": "event-balanced sampling", "B128": "batch 128"}.items():
    FEATURES[n] = (f"sensors + 53 features, {t}", "24 hours")


def durations():
    """Seconds of model fitting and scoring per (variant, name), from the run logs (latest log wins per fold)."""
    seen = {}
    for p in sorted((C.OUT / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime):
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^([AB]) (\S+) fold (\d) (\d+)s$", line)
            if m:
                seen[(m[1], m[2], m[3])] = int(m[4])
    out = {}
    for (v, name, _), s in seen.items():
        out[(v, name)] = out.get((v, name), 0) + s
    for v in "AB":
        for d in (C.OUT / "oof" / v).glob("*__lstm*"):
            infos = [json.loads(p.read_text()) for p in d.glob("info*.json")]
            if infos:
                out[(v, d.name)] = sum(i["train_s"] for i in infos)
    return out


def rows_from(source, table, verdict, seconds):
    out = []
    for r in table.to_dict("records"):
        name = r["name"]
        change = name.split("__")[0]
        model = name.split("__")[1] if "__" in name else name
        if source == "ensembles":
            change, model = name, "combined"
        key = re.sub(r"^L(STM)?$", "lstm", model)
        feats_, hist = FEATURES.get(change, ("", ""))
        if source == "ensembles":
            feats_, hist = ("combination of saved scores", "as members")
        j = verdict.get((source, name))
        is_control = change == "control" or name.startswith("single_") or (source == "p10" and change == "L01")
        decision, reason = ("control", "") if is_control else ((j["rule_v2"], j["reason"]) if j else ("not judged", ""))
        out.append({"experiment": verdicts.SOURCES[source] if source != "p06" else verdicts.P06_ID.get(change, "P06/P07"), "change": change, "model": key,
                    "variant": r["variant"], "budget": r["budget"], "feature_set": feats_, "history_length": hist,
                    "ts_precision": r.get("precision"), "ts_recall": r.get("recall"), "f1": r.get("f1"), "ap": r.get("ap"), "roc_auc": r.get("auc"),
                    "brier": r.get("brier_calibrated"), "alert_precision": r.get("alert_precision"), "eligible_episodes": r.get("faults"), "detected": r.get("detected"),
                    "detected_7d_early": r.get("early7"), "early_share": r.get("early7_share"), "median_lead_days": r.get("median_lead_days"),
                    "false_alerts_per_chiller_month": r.get("fa_per_chiller_month"), "time_in_alert": r.get("time_in_alert"),
                    "training_seconds": seconds.get((r["variant"], name)), "rule_v1": (j or {}).get("rule_v1", ""), "decision": decision, "reason": reason,
                    "source": source, "name": name})
    return out


def main():
    vp = C.OUT / "verdicts.csv"
    verdict = {(r["source"], r["name"]): r for r in pd.read_csv(vp).to_dict("records")} if vp.exists() else {}
    seconds = durations()
    rows = []
    for source in verdicts.SOURCES:
        t = verdicts.read(source)
        if t is not None:
            rows += rows_from(source, t, verdict, seconds)
    # alert rules (P16) have alert columns only
    for v in "AB":
        p = C.OUT / "p16" / f"alerts_{v}.csv"
        if p.exists():
            for r in pd.read_csv(p).to_dict("records"):
                rows.append({"experiment": "P16", "change": r["rule"], "model": r["model"], "variant": v, "budget": r["budget"], "feature_set": BASE[0],
                             "history_length": BASE[1], "alert_precision": r["alert_precision"], "eligible_episodes": r["faults"], "detected": r["detected"],
                             "detected_7d_early": r["early7"], "early_share": r["early7_share"], "false_alerts_per_chiller_month": r["fa_per_chiller_month"],
                             "time_in_alert": r["time_in_alert"], "decision": "control" if r["rule"] == "absolute" else "see report", "source": "p16",
                             "name": f"{r['rule']}__{r['model']}"})
        p = C.OUT / "p04" / f"matched_{v}.csv"
        if p.exists():
            t = pd.read_csv(p)
            for r in t[t["mode"] == "nested"].to_dict("records"):
                rows.append({"experiment": "P04", "change": r["system"], "model": r["system"], "variant": v, "budget": r["budget"], "feature_set": r.get("phase"),
                             "ts_precision": r.get("precision"), "ts_recall": r.get("recall"), "f1": r.get("f1"), "ap": r.get("ap_foldmean"), "roc_auc": r.get("roc_auc"),
                             "alert_precision": r.get("alert_precision"), "eligible_episodes": r.get("faults"), "detected": r.get("detected"),
                             "detected_7d_early": r.get("early7"), "early_share": r.get("early7_share"), "median_lead_days": r.get("median_lead_days"),
                             "false_alerts_per_chiller_month": r.get("fa_per_chiller_month"), "time_in_alert": r.get("time_in_alert"), "decision": "comparison",
                             "source": "p04", "name": r["system"]})
    out = pd.DataFrame(rows)
    ci = C.OUT / "report" / "intervals.csv"
    if ci.exists():
        out = out.merge(pd.read_csv(ci), on=["source", "name", "variant", "budget"], how="left")
    out.to_csv(C.out_dir("report") / "experiments.csv", index=False)
    print(len(out), "rows;", out.experiment.nunique(), "experiment ids")


if __name__ == "__main__":
    main()
