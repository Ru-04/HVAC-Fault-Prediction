"""Consolidated final-test report for the frozen Original candidate (A and B separately; regular and irregular separately and pooled), with comparison to the
development out-of-fold results and the confirmation fleets. Reads only saved files: the sealed run's scores and result tables, and the earlier result tables.

    python phase3/src/submission/full_report.py sealed       ->  phase3/outputs_submission/sealed/report/  and  phase3/docs/final_test_report.md
    python phase3/src/submission/full_report.py rehearsal    ->  the same on the non-sealed rehearsal (code check only)

Definitions (fixed before the sealed run):
  window level   one scored 15-minute row; label = a fault onset follows within 14 days; positive prediction = score >= the frozen threshold
  average precision (AP)   sklearn.metrics.average_precision_score: step-wise sum of (R_n - R_{n-1}) * P_n over the precision-recall curve, no interpolation
  PR-AUC         sklearn.metrics.auc(recall, precision) on precision_recall_curve: trapezoidal area (can differ slightly from AP)
  Brier score    mean squared difference between score and the 0/1 label; reference = always predicting the base rate
  eligible faults   fault episodes whose 14-day window lies inside the scored period (one per fault onset used by the evaluation)
  warning lead   days from the opening of the first true alert to the fault onset; "warned >= 7 days" needs lead >= 7. A fault is not "detected 14 days ahead" merely because the
                 label horizon is 14 days: leads are measured and binned as [0,3), [3,7), [7,14] days (non-overlapping; 14 closes the last bin)
  intervals      95 %, resampling whole chillers (rows of one chiller are not independent); omitted for fewer than 5 chillers
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

ROOT = HERE.parents[2]
OUTS = ROOT / "phase3" / "outputs_submission"
SUBMITTED = "final (RF + degradation features)"
BINS = [("0 to 3 days", 0, 3), ("3 to 7 days", 3, 7), ("7 to 14 days", 7, 14.0000001)]
KEY = [("accuracy", "Accuracy", 1), ("precision", "Precision", 1), ("recall", "Recall", 1), ("f1", "F1", 1), ("average_precision_pooled", "Average precision", 1), ("pr_auc_trapezoid", "PR-AUC (trapezoid)", 1),
       ("roc_auc_pooled", "ROC-AUC", 1), ("brier", "Brier score", -1), ("fault_detection", "Fault detection", 1), ("early_warning_ge7d", "Warned >= 7 d ahead", 1),
       ("alert_precision", "Alert precision (event level)", 1), ("false_alerts_per_chiller_month", "False alerts / chiller-month", -1)]
rng = np.random.default_rng(4242)


def pooled_extra(per_chiller, boot=400, stride=4):
    """per_chiller: list of (y, s) arrays. Brier, base-rate Brier, PR-AUC (trapezoid) and intervals."""
    y = np.concatenate([a for a, _ in per_chiller])
    s = np.concatenate([b for _, b in per_chiller])
    p, r, _ = precision_recall_curve(y, s)
    out = {"rows": len(y), "positives": int(y.sum()), "base_rate": float(y.mean()), "brier": float(np.mean((s - y) ** 2)), "brier_base_rate_guess": float(np.mean((y.mean() - y) ** 2)),
           "pr_auc_trapezoid": float(auc(r, p)), "average_precision_check": float(average_precision_score(y, s))}
    n = len(per_chiller)
    if n >= 5:
        sse = np.array([[np.sum((b - a) ** 2), len(a)] for a, b in per_chiller])
        pick = rng.integers(0, n, (boot, n))
        briers = sse[pick, 0].sum(1) / sse[pick, 1].sum(1)
        out["brier_lo"], out["brier_hi"] = (float(x) for x in np.percentile(briers, [2.5, 97.5]))
        ys, ss = [a[::stride] for a, _ in per_chiller], [b[::stride] for _, b in per_chiller]
        vals = []
        for pk in rng.integers(0, n, (150, n)):
            yy, sc = np.concatenate([ys[i] for i in pk]), np.concatenate([ss[i] for i in pk])
            pp, rr, _ = precision_recall_curve(yy, sc)
            vals.append(auc(rr, pp))
        out["pr_auc_trapezoid_lo"], out["pr_auc_trapezoid_hi"] = (float(x) for x in np.percentile(vals, [2.5, 97.5]))
    return out


def from_containers(cs):
    arr = []
    for c in cs:
        m = c["scored"] & ~np.isnan(c["score"])
        arr.append((np.asarray(c["label"][m], float), np.asarray(c["score"][m], float)))
    return pooled_extra(arr)


def from_prediction_files(frames):
    arr = []
    for f in frames:
        for _, h in f.groupby("chiller"):
            m = (h.scored == 1) & h.score.notna()
            arr.append((h.label_14d[m].to_numpy(float), h.score[m].to_numpy(float)))
    return pooled_extra(arr)


def lead_tables(ev, groups):
    """Warning-lead distribution per group from an events table (columns group, type, detected, lead_days)."""
    rows, hist, types = [], [], []
    for g in groups:
        e = ev if g == "all" else ev[ev.group == g]
        n = len(e)
        lead = e.lead_days.dropna()
        row = {"group": g, "eligible_faults": n, "detected": len(lead), "detected_pct": 100 * len(lead) / n if n else np.nan, "missed": n - len(lead),
               "warned_ge7": int((lead >= 7).sum()), "warned_ge7_pct": 100 * (lead >= 7).sum() / n if n else np.nan,
               "lead_mean": lead.mean(), "lead_median": lead.median(), "lead_min": lead.min(), "lead_q25": lead.quantile(.25), "lead_q75": lead.quantile(.75), "lead_max": lead.max()}
        for name, lo, hi in BINS:
            k = int(((lead >= lo) & (lead < hi)).sum())
            row[name + " n"], row[name + " % of eligible"], row[name + " % of detected"] = k, 100 * k / n if n else np.nan, 100 * k / len(lead) if len(lead) else np.nan
        row["missed % of eligible"] = 100 * (n - len(lead)) / n if n else np.nan
        rows.append(row)
        for day in range(0, 15):
            hist.append({"group": g, "lead_from_days": day, "faults": int(((lead >= day) & (lead < day + 1 if day < 14 else lead <= 14)).sum())})
        for t, h in e.groupby("type"):
            d = h.lead_days.dropna()
            types.append({"group": g, "type": t, "eligible_faults": len(h), "detected": len(d), "warned_ge7": int((d >= 7).sum()), "lead_mean": d.mean(), "lead_median": d.median()})
    return pd.DataFrame(rows), pd.DataFrame(hist), pd.DataFrame(types)


def pick(df, **cond):
    for k, v in cond.items():
        df = df[df[k] == v]
    return df.iloc[0]


def fmt(x, lo=None, hi=None, d=3):
    if pd.isna(x):
        return "n/a"
    return f"{x:.{d}f}" + ("" if lo is None or pd.isna(lo) else f" [{lo:.{d}f}, {hi:.{d}f}]")


def main(mode):
    cfg_dir = OUTS / ("sealed" if mode == "sealed" else "rehearsal")
    out = cfg_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    import joblib
    names = {"sealed": ("final_test", "final_test_irregular"), "rehearsal": ("pilot", "irregular_dev")}[mode]
    group_name = {names[0]: "regular schedule", names[1]: "irregular schedule"}
    md = [f"# Final-test report: frozen Original candidate ({'SEALED final_test and final_test_irregular' if mode == 'sealed' else 'REHEARSAL on pilot and irregular_dev, not the final test'})\n"]
    summary = {}
    for v in "AB":
        win, alr = (pd.read_csv(cfg_dir / f"{n}_{v}.csv") for n in ("window", "alert"))
        ev = pd.read_csv(cfg_dir / f"events_{v}.csv")
        leads = pd.read_csv(cfg_dir / f"lead_times_{v}.csv")
        containers = joblib.load(cfg_dir / f"scored_{v}.joblib")
        groups = ["all", "regular schedule", "irregular schedule"]
        extra = {g: from_containers(containers if g == "all" else [c for c in containers if c["group"] == g]) for g in groups}
        ld, hist, types = lead_tables(ev, groups)
        # development and confirmation references (same definitions)
        wd, ad = pd.read_csv(OUTS / "metrics" / f"window_dev_{v}.csv"), pd.read_csv(OUTS / "metrics" / f"alert_dev_{v}.csv")
        wc, ac = pd.read_csv(OUTS / "metrics" / f"window_confirm_{v}.csv"), pd.read_csv(OUTS / "metrics" / f"alert_confirm_{v}.csv")
        evd = pd.read_csv(OUTS / "metrics" / f"events_dev_{v}.csv")
        evd = evd[(evd.system == SUBMITTED) & (evd.alert_expiry_days == 7)]
        evc = pd.read_csv(OUTS / "metrics" / f"events_confirm_{v}.csv")
        dev_pred = pd.read_csv(ROOT / "phase3" / "outputs" / "predictions" / f"predictions_dev_oof_{v}.csv.gz").rename(columns={"score_final_rf": "score"})
        conf_sets = ("pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev")
        conf_files = {s: pd.read_csv(ROOT / "phase3" / "outputs" / "predictions" / f"predictions_{v}_{s}.csv.gz") for s in conf_sets}
        ref_extra = {"development out-of-fold": from_prediction_files([dev_pred]), "confirmation fleets (all)": from_prediction_files(conf_files.values()),
                     "confirmation: regular schedule": from_prediction_files([conf_files[s] for s in ("pilot", "rep1", "rep2", "rep3")]),
                     "confirmation: irregular schedule": from_prediction_files([conf_files["irregular_dev"]])}
        ref_ld = {"development out-of-fold": lead_tables(evd.assign(group="all"), ["all"])[0], "confirmation fleets (all)": lead_tables(evc, ["all"])[0],
                  "confirmation: regular schedule": lead_tables(evc, ["regular schedule"])[0], "confirmation: irregular schedule": lead_tables(evc, ["irregular schedule"])[0]}

        def ref_row(label):
            if label == "development out-of-fold":
                w = pick(wd, system=SUBMITTED, alert_expiry_days=7, group="all", threshold_kind="alert threshold (nested)")
                a = pick(ad, system=SUBMITTED, alert_expiry_days=7, group="all")
            else:
                g = {"confirmation fleets (all)": "all", "confirmation: regular schedule": "regular schedule", "confirmation: irregular schedule": "irregular schedule"}[label]
                w = pick(wc, group=g, threshold_kind="alert threshold (frozen rule)")
                a = pick(ac, group=g)
            return {**w.to_dict(), **{k: a[k] for k in a.index if k not in w.index or k.startswith(("fault_", "early", "alert_", "false", "time_in"))}, **ref_extra[label]}

        refs = {k: ref_row(k) for k in ref_extra}
        # result table per sealed group
        rows = []
        for g in groups:
            w = pick(win, group=g)
            a = pick(alr, group=g)
            rows.append({"group": g, "chillers": int(a.chillers), **{k: w[k] for k in w.index if k in ("accuracy", "precision", "recall", "f1", "f2", "specificity", "average_precision_pooled", "roc_auc_pooled", "TP", "FP", "FN", "TN", "prevalence")},
                         **{k + suffix: w.get(k + suffix, np.nan) for k in ("accuracy", "precision", "recall", "f1", "average_precision", "roc_auc") for suffix in ("_lo", "_hi")},
                         **{k: a[k] for k in a.index if k in ("fault_events", "events_detected", "true_alerts", "false_alerts", "alerts_total", "fault_detection", "early_warning_ge7d", "alert_precision",
                                                              "false_alerts_per_chiller_month", "time_in_alert") or k.endswith(("_lo", "_hi"))},
                         **extra[g]})
        table = pd.DataFrame(rows)
        table.to_csv(out / f"results_{v}.csv", index=False)
        ld.to_csv(out / f"lead_distribution_{v}.csv", index=False)
        hist.to_csv(out / f"lead_histogram_{v}.csv", index=False)
        types.to_csv(out / f"by_fault_type_{v}.csv", index=False)
        pd.DataFrame(refs).T.to_csv(out / f"reference_rows_{v}.csv")
        summary[v] = table

        md.append(f"## Original {v}\n")
        md.append("### Results on the final-test fleets (frozen model, frozen alert rule)\n")
        head = ["Group", "Chillers", "Eligible faults", "Accuracy", "Precision", "Recall", "F1", "Average precision", "PR-AUC (trapezoid)", "ROC-AUC", "Brier (base-rate guess)"]
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for _, r in table.iterrows():
            md.append("| " + " | ".join([r.group, str(int(r.chillers)), str(int(r.fault_events)), fmt(r.accuracy, r.accuracy_lo, r.accuracy_hi), fmt(r.precision, r.precision_lo, r.precision_hi), fmt(r.recall, r.recall_lo, r.recall_hi),
                                          fmt(r.f1, r.f1_lo, r.f1_hi), fmt(r.average_precision_pooled, r.average_precision_lo, r.average_precision_hi), fmt(r.pr_auc_trapezoid, r.get("pr_auc_trapezoid_lo"), r.get("pr_auc_trapezoid_hi")),
                                          fmt(r.roc_auc_pooled, r.roc_auc_lo, r.roc_auc_hi), fmt(r.brier, r.get("brier_lo"), r.get("brier_hi")) + f" ({r.brier_base_rate_guess:.3f})"]) + " |")
        md.append("\nPositive-label share (no-skill average precision): " + ", ".join(f"{r.group} {r.prevalence:.3f}" for _, r in table.iterrows()) + ".\n")
        head = ["Group", "Eligible faults", "Detected (n, %)", "Warned >= 7 d (n, %)", "Mean lead (d)", "Median lead (d)", "Alert precision (event level)", "False alerts / chiller-month", "Time in alert"]
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for g, (_, r), (_, l), (_, lt) in zip(groups, table.iterrows(), ld.iterrows(), leads[leads.group.isin(groups)].set_index("group").loc[groups].reset_index().iterrows()):
            md.append("| " + " | ".join([g, str(int(r.fault_events)), f"{int(r.events_detected)} ({100 * r.fault_detection:.1f} %) [{100 * r.fault_detection_lo:.1f}, {100 * r.fault_detection_hi:.1f}]" if "fault_detection_lo" in r and not pd.isna(r.fault_detection_lo) else f"{int(r.events_detected)} ({100 * r.fault_detection:.1f} %)",
                                          f"{int(l.warned_ge7)} ({l.warned_ge7_pct:.1f} %) [{100 * r.early_warning_ge7d_lo:.1f}, {100 * r.early_warning_ge7d_hi:.1f}]" if "early_warning_ge7d_lo" in r and not pd.isna(r.early_warning_ge7d_lo) else f"{int(l.warned_ge7)} ({l.warned_ge7_pct:.1f} %)",
                                          fmt(lt.lead_mean_days, lt.get("lead_mean_lo"), lt.get("lead_mean_hi"), 2), fmt(lt.lead_median_days, lt.get("lead_median_lo"), lt.get("lead_median_hi"), 2),
                                          fmt(r.alert_precision, r.get("alert_precision_lo"), r.get("alert_precision_hi")), fmt(r.false_alerts_per_chiller_month, r.get("false_alerts_per_chiller_month_lo"), r.get("false_alerts_per_chiller_month_hi")),
                                          fmt(r.time_in_alert, r.get("time_in_alert_lo"), r.get("time_in_alert_hi"))]) + " |")
        md.append("\n### Distribution of the first warning before onset (non-overlapping intervals; share of all eligible faults)\n")
        head = ["Group", "Eligible", "0 to 3 d", "3 to 7 d", "7 to 14 d", "Not detected", "Lead min / Q1 / median / Q3 / max (d)"]
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for _, l in ld.iterrows():
            md.append("| " + " | ".join([l.group, str(int(l.eligible_faults))] + [f"{int(l[b + ' n'])} ({l[b + ' % of eligible']:.1f} %)" for b, _, _ in BINS] + [f"{int(l.missed)} ({l['missed % of eligible']:.1f} %)",
                                          f"{l.lead_min:.1f} / {l.lead_q25:.1f} / {l.lead_median:.1f} / {l.lead_q75:.1f} / {l.lead_max:.1f}"]) + " |")
        md.append("\nLead is the time from the first true alert to the onset, so 'warned 7 to 14 days ahead' means a measured lead, not the 14-day label horizon. Day-by-day histogram: `phase3/outputs_submission/sealed/report/lead_histogram_" + v + ".csv`; by fault type: `phase3/outputs_submission/sealed/report/by_fault_type_" + v + ".csv`.\n")
        md.append("### Comparison with development and confirmation results (point estimates; development interval in brackets)\n")
        for g, ref_names in (("regular schedule", ("development out-of-fold", "confirmation: regular schedule")), ("irregular schedule", ("development out-of-fold", "confirmation: irregular schedule")), ("all", ("development out-of-fold", "confirmation fleets (all)"))):
            r = pick(table, group=g)
            md.append(f"**Final test, {g if g != 'all' else 'both sets pooled'}** against " + " and ".join(ref_names) + ".\n")
            head = ["Metric", "Final test", ] + [n for n in ref_names] + ["Change vs development", "Reading"]
            md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
            for key, label, sign in KEY:
                x = r.get(key)
                dev = refs["development out-of-fold"]
                lo, hi = dev.get(key + "_lo", dev.get(key.replace("_pooled", "") + "_lo")), dev.get(key + "_hi", dev.get(key.replace("_pooled", "") + "_hi"))
                delta = x - dev[key]
                worse = (delta * sign < 0)
                outside = worse and not pd.isna(lo) and ((sign > 0 and x < lo) or (sign < 0 and x > hi))
                reading = ("WORSE than the development interval" if outside else ("worse, within the development interval" if worse else "not worse"))
                md.append("| " + " | ".join([label, fmt(x), *[fmt(refs[n][key]) for n in ref_names], f"{delta:+.3f}", reading]) + " |")
            lead_f = pick(ld, group=g)
            refl = [ref_ld[n].iloc[0] for n in ref_names]
            md.append("| Mean / median lead (d) | " + f"{lead_f.lead_mean:.2f} / {lead_f.lead_median:.2f} | " + " | ".join(f"{x.lead_mean:.2f} / {x.lead_median:.2f}" for x in refl) + " | | |")
            md.append("")
    # targets stated by the owner: reported as met / not met, never used to change anything
    md.append("## Targets stated by the owner, checked on the final-test results (targets, not acceptance gates)\n")
    md.append("| Variant | Group | Accuracy > .80 | Precision > .75 | F1 > .60 | Detection (A > .95, B > .85) | False alerts <= .5 / chiller-month | Average precision not below Original development |")
    md.append("|---|---|---|---|---|---|---|---|")
    for v in "AB":
        wd = pd.read_csv(OUTS / "metrics" / f"window_dev_{v}.csv")
        ap_dev = pick(wd, system=SUBMITTED, alert_expiry_days=7, group="all", threshold_kind="alert threshold (nested)").average_precision_pooled
        for _, r in summary[v].iterrows():
            det_t = .95 if v == "A" else .85
            ok = lambda c: "met" if c else "NOT met"
            md.append(f"| {v} | {r.group} | {r.accuracy:.3f} {ok(r.accuracy > .8)} | {r.precision:.3f} {ok(r.precision > .75)} | {r.f1:.3f} {ok(r.f1 > .6)} | {r.fault_detection:.3f} {ok(r.fault_detection > det_t)} | "
                      f"{r.false_alerts_per_chiller_month:.3f} {ok(r.false_alerts_per_chiller_month <= .5)} | {r.average_precision_pooled:.3f} vs {ap_dev:.3f} {ok(r.average_precision_pooled >= ap_dev)} |")
    md.append("")
    (out / "report_sections.md").write_text("\n".join(md), encoding="utf-8")
    if mode == "sealed":
        (ROOT / "phase3" / "docs" / "final_test_report.md").write_text("\n".join(md), encoding="utf-8")
    print("written", out.relative_to(ROOT), len(md), "lines")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("sealed", "rehearsal"):
        sys.exit("usage: full_report.py sealed|rehearsal")
    main(sys.argv[1])
