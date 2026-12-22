"""Markdown tables of the Original candidate's results (A and B separately) from phase3/outputs_submission/metrics/*.csv.

    python phase3/src/submission/build_tables.py   ->  phase3/outputs_submission/results_tables.md

Every number is read from a CSV written by original_report.py (and alert_check.py); nothing is typed in by hand.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "phase3" / "outputs_submission"
M = OUT / "metrics"
SUBMITTED = "final (RF + degradation features)"
CONTROL = "control (original RF)"


def f3(x):
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def ci(row, key, digits=3):
    point = row[key]
    lo, hi = row.get(key + "_lo", np.nan), row.get(key + "_hi", np.nan)
    if pd.isna(point):
        return "n/a"
    return f"{point:.{digits}f}" + ("" if pd.isna(lo) else f" [{lo:.{digits}f}, {hi:.{digits}f}]")


def metric_table(win, alr, leads, rows, title_col="Setting"):
    """rows: list of (label, window-row, alert-row, lead-row)."""
    head = [title_col, "Chillers / faults", "Accuracy", "Precision", "Recall", "F1", "Average precision", "ROC-AUC", "Detection", "Warned 7+ d ahead", "Alert precision",
            "False alerts / chiller-month", "Mean lead (d)", "Median lead (d)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, w, a, l in rows:
        lines.append("| " + " | ".join([label, f"{int(a['chillers'])} / {int(a['fault_events'])}", ci(w, "accuracy"), ci(w, "precision"), ci(w, "recall"), ci(w, "f1"),
                                        f"{w['average_precision_pooled']:.3f}" + ("" if pd.isna(w.get("average_precision_lo", np.nan)) else f" [{w['average_precision_lo']:.3f}, {w['average_precision_hi']:.3f}]"),
                                        f"{w['roc_auc_pooled']:.3f}" + ("" if pd.isna(w.get("roc_auc_lo", np.nan)) else f" [{w['roc_auc_lo']:.3f}, {w['roc_auc_hi']:.3f}]"),
                                        f"{a['fault_detection']:.3f} ({int(a['events_detected'])}/{int(a['fault_events'])})" + ("" if pd.isna(a.get("fault_detection_lo", np.nan)) else f" [{a['fault_detection_lo']:.3f}, {a['fault_detection_hi']:.3f}]"),
                                        f"{a['early_warning_ge7d']:.3f} ({int(round(a['early_warning_ge7d'] * a['fault_events']))}/{int(a['fault_events'])})" + ("" if pd.isna(a.get("early_warning_ge7d_lo", np.nan)) else f" [{a['early_warning_ge7d_lo']:.3f}, {a['early_warning_ge7d_hi']:.3f}]"),
                                        ci(a, "alert_precision"), ci(a, "false_alerts_per_chiller_month"),
                                        f"{l['lead_mean_days']:.2f}" + ("" if pd.isna(l.get("lead_mean_lo", np.nan)) else f" [{l['lead_mean_lo']:.2f}, {l['lead_mean_hi']:.2f}]"),
                                        f"{l['lead_median_days']:.2f}" + ("" if pd.isna(l.get("lead_median_lo", np.nan)) else f" [{l['lead_median_lo']:.2f}, {l['lead_median_hi']:.2f}]")]) + " |")
    return "\n".join(lines)


def pick(df, **cond):
    for k, v in cond.items():
        df = df[df[k] == v]
    assert len(df) == 1, (cond, len(df))
    return df.iloc[0]


def variant_block(v):
    wd, ad, ld = (pd.read_csv(M / f"{n}_{v}.csv") for n in ("window_dev", "alert_dev", "lead_times"))
    wc, ac = pd.read_csv(M / f"window_confirm_{v}.csv"), pd.read_csv(M / f"alert_confirm_{v}.csv")
    dev_rows = []
    for label, system, exp, kind in [("**Submitted: final forest, 7-day expiry**", SUBMITTED, 7, "alert threshold (nested)"),
                                      ("Final forest, 14-day expiry", SUBMITTED, 14, "alert threshold (nested)"),
                                      ("Control forest (53 features), 7-day expiry", CONTROL, 7, "alert threshold (nested)"),
                                      ("Control forest (53 features), 14-day expiry", CONTROL, 14, "alert threshold (nested)")]:
        dev_rows.append((label, pick(wd, system=system, alert_expiry_days=exp, threshold_kind=kind, group="all"), pick(ad, system=system, alert_expiry_days=exp, group="all"),
                         pick(ld[ld.split == "development out-of-fold"], system=system, alert_expiry_days=exp, group="all")))
    f1w = pick(wd, system=SUBMITTED, alert_expiry_days=7, threshold_kind="F1-maximising threshold (nested)", group="all")
    f1_line = (f"Same forest at the F1-maximising window threshold instead of the alert threshold (more recall, less precision): accuracy {f1w['accuracy']:.3f}, precision {f1w['precision']:.3f}, "
               f"recall {f1w['recall']:.3f}, F1 {f1w['f1']:.3f}, F2 {f1w['f2']:.3f}, specificity {f1w['specificity']:.3f} (average precision and ROC-AUC are threshold-free and unchanged).")
    conf_rows = []
    for g in ["all", "regular schedule", "irregular schedule", "memoryless schedule", "stress"]:
        conf_rows.append((g if g != "all" else "**All confirmation fleets**", pick(wc, group=g, threshold_kind="alert threshold (frozen rule)"), pick(ac, group=g),
                          pick(ld[ld.split == "confirmation fleets (not untouched)"], group=g)))
    fleets = pd.read_csv(M / f"by_fleet_confirm_{v}.csv")
    fl = ["| Fleet | Chillers | Faults | Accuracy | Precision | Recall | F1 | Average precision | Detection | Warned 7+ d | Alert precision | False alerts / chiller-month |", "|" + "---|" * 12]
    for _, r in fleets.iterrows():
        fl.append(f"| {r['fleet']} | {int(r['chillers'])} | {int(r['fault_events'])} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['average_precision_pooled']:.3f} | "
                  f"{r['fault_detection']:.3f} | {r['early_warning_ge7d']:.3f} | {r['alert_precision']:.3f} | {r['false_alerts_per_chiller_month']:.3f} |")
    return (f"### Original {v}\n\n**Development out-of-fold** (24 chillers, 4 folds of 6 chillers, 14-day purge; the alert setting of each fold is chosen on the other three folds, so the numbers are not "
            f"fitted to the chillers they describe). 95 % intervals resample whole chillers.\n\n" + metric_table(None, None, None, dev_rows) + "\n\n" + f1_line +
            f"\n\n**Confirmation fleets** (seven further Original fleets, scored with the saved forest and the saved alert rule; looked at in Phase 2, so *not* untouched test data).\n\n" +
            metric_table(None, None, None, conf_rows, "Group") + "\n\nFleet by fleet (weak fleets are kept):\n\n" + "\n".join(fl))


def alert_block():
    out = []
    for v in "AB":
        d = pd.read_csv(OUT / "alert_check" / f"{v}.csv")
        out.append(f"**Variant {v}** (final forest, development out-of-fold, 0.5 false-alert budget; differences are candidate minus deployed 7-day rule, paired over chillers)\n")
        out.append("| Alert expiry (days) | Detection | Warned 7+ d | Difference in warned 7+ d [95 %] | Alert precision | False alerts / chiller-month | Meets pre-declared criteria |")
        out.append("|---|---|---|---|---|---|---|")
        for _, r in d.iterrows():
            out.append(f"| {int(r['alert_expiry_days'])}{' (deployed)' if r['deployed'] else ''} | {r['fault_detection']:.3f} | {r['early_warning_ge7d']:.3f} | "
                       f"{r['early_warning_ge7d_minus_deployed']:+.3f} [{r['early_warning_ge7d_diff_lo']:+.3f}, {r['early_warning_ge7d_diff_hi']:+.3f}] | {r['alert_precision']:.3f} | "
                       f"{r['false_alerts_per_chiller_month']:.3f} | {'yes' if r['meets_criteria_in_this_variant'] else 'no'} |")
        out.append("")
    return "\n".join(out)


def main():
    text = "# Results tables (generated by build_tables.py)\n\n" + variant_block("A") + "\n\n" + variant_block("B") + "\n\n## Alert-expiry check (development only)\n\n" + alert_block() + "\n"
    (OUT / "results_tables.md").write_text(text, encoding="utf-8")
    print(text[:3000])


if __name__ == "__main__":
    main()
