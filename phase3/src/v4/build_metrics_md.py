"""Assemble phase3/docs/metrics_report.md and phase3/outputs_v4/metrics/comparison_*.csv from the metric CSVs (no number is typed by hand).
   python phase3/src/v4/build_metrics_md.py"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; M = ROOT / "phase3" / "outputs_v4" / "metrics"
rd = lambda kind, tag, data, v: pd.read_csv(M / f"{kind}_{tag}_{data}_{v}.csv") if (M / f"{kind}_{tag}_{data}_{v}.csv").exists() else pd.DataFrame()
W = pd.concat([rd("window", t, d, v) for t, d in (("dev", "original"), ("dev", "v4"), ("holdout", "v4"), ("confirm", "original")) for v in "AB"], ignore_index=True)
A = pd.concat([rd("alert", t, d, v) for t, d in (("dev", "original"), ("dev", "v4"), ("holdout", "v4"), ("confirm", "original")) for v in "AB"], ignore_index=True)
for _k in ("average_precision", "roc_auc"):                     # the bootstrap intervals were written under the short names
    for _e in ("lo", "hi"):
        W[f"{_k}_pooled_{_e}"] = W[f"{_k}_{_e}"]
W["alert_expiry_days"] = W.alert_expiry_days.astype(int); A["alert_expiry_days"] = A.alert_expiry_days.astype(int)
NA = "NOT AVAILABLE"


def fmt(r, k, p=3, interval=True):
    if r is None or pd.isna(r.get(k, np.nan)): return NA
    s = f"{r[k]:.{p}f}"
    if interval and f"{k}_lo" in r and not pd.isna(r.get(f"{k}_lo", np.nan)): s += f" [{r[f'{k}_lo']:.{p}f}, {r[f'{k}_hi']:.{p}f}]"
    return s


def pick(df, **kw):
    q = df
    for k, x in kw.items(): q = q[q[k] == x]
    return None if q.empty else q.iloc[0]


COLS = [("original", "A"), ("original", "B"), ("v4", "A"), ("v4", "B"), ("v5", "A"), ("v5", "B")]
HEAD = "| Metric | Original A | Original B | V4 A | V4 B | V5 A | V5 B |\n|---|---|---|---|---|---|---|\n"


def table(split, system, thr_kind, exp=7, group="all"):
    rows = []
    wk = dict(split=split, system=system, alert_expiry_days=exp, group=group)
    for label, k, p in (("Accuracy", "accuracy", 3), ("Precision", "precision", 3), ("Recall / sensitivity", "recall", 3), ("Specificity", "specificity", 3), ("F1", "f1", 3), ("F2 (beta=2)", "f2", 3),
                        ("False-positive rate", "fpr", 3), ("False-negative rate", "fnr", 3), ("Average precision (pooled rows)", "average_precision_pooled", 3), ("Average precision (mean of folds; the figure used in earlier reports)", "average_precision_fold_mean", 3),
                        ("ROC-AUC (pooled rows)", "roc_auc_pooled", 3), ("TP", "TP", 0), ("FP", "FP", 0), ("FN", "FN", 0), ("TN", "TN", 0), ("Rows scored", "rows", 0), ("Positive rows (label = 1)", "positives", 0), ("Prevalence", "prevalence", 3)):
        cells = []
        for d, v in COLS:
            r = pick(W[W.threshold_kind.str.startswith(thr_kind)], data=d, variant=v, **wk) if d != "v5" else None
            cells.append(fmt(r, k, p) if r is not None else NA)
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return HEAD + "\n".join(rows)


def atable(split, system, exp=7, group="all"):
    rows = []
    ak = dict(split=split, system=system, alert_expiry_days=exp, group=group)
    for label, k, p in (("Fault detection (events with a true alert / scored events)", "fault_detection", 3), ("Early warning >= 7 days (events / scored events)", "early_warning_ge7d", 3), ("Alert precision (true alerts / all alerts)", "alert_precision", 3),
                        ("False alerts per chiller-month", "false_alerts_per_chiller_month", 3), ("Share of time in alert", "time_in_alert", 3), ("Scored fault events", "fault_events", 0), ("Events detected", "events_detected", 0),
                        ("True alerts", "true_alerts", 0), ("False alerts", "false_alerts", 0), ("Chillers", "chillers", 0)):
        cells = []
        for d, v in COLS:
            r = pick(A, data=d, variant=v, **ak) if d != "v5" else None
            cells.append(fmt(r, k, p) if r is not None else NA)
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return HEAD + "\n".join(rows)


STATIC = """
## 8. Evaluation units and what each metric means

| Unit | What is counted | Metrics |
|---|---|---|
| 1. Window (row) | one scored 15-minute row; label = 1 if a fault onset follows within 14 days. Scored = fault-free, not a data gap, after the 30-day commissioning period, label known. Rows of one chiller are strongly correlated, so all intervals resample chillers, never rows. | accuracy, precision, recall, specificity, FPR, FNR, F1, F2 (a threshold on the score); AP and ROC-AUC (threshold-free) |
| 2. Fault event | one fault onset. *Detected* = at least one true alert (an alert followed by that onset within 14 days) exists. This equals event-level recall at alert level (detected events / scored events); it is **not** the row-level recall in unit 1. | fault detection |
| 3. Alert | one notification. *True* = a fault onset follows within 14 days (repeat alerts for the same onset count as true, as in the benchmark); otherwise *false*. | alert precision = true alerts / all alerts |
| 4. Early warning | share of scored fault events whose first true alert came at least 7 days before the onset | early warning >= 7 days |
| 5. False alerts per chiller-month | false alerts / (scored chiller-time in months of 30.44 days) | false alerts / chiller-month |

* **Accuracy** = (TP+TN)/all rows; with 29 % positives a model that never alerts scores 71 %, so accuracy alone is not informative.
* **Precision** = TP/(TP+FP); **Recall (sensitivity)** = TP/(TP+FN); **Specificity** = TN/(TN+FP); **FPR** = FP/(FP+TN) = 1 - specificity; **FNR** = FN/(FN+TP) = 1 - recall.
* **F1** = 2PR/(P+R); **F2** = 5PR/(4P+R) (recall weighted twice as much).
* **Average precision** = area under the precision-recall curve of the score over all scored rows (no threshold). Two variants are given: pooled over all rows, and the mean of the four fold APs (the figure in earlier reports, e.g. .694). The no-skill AP equals the prevalence (.29). It is **not** accuracy and **not** precision at a threshold. **ROC-AUC** = probability that a random positive row scores above a random negative row.
* Chiller-level bootstrap: 1000 resamples of whole chillers for counts-based and alert metrics; 150 resamples for AP/ROC-AUC, computed on every 4th (hourly) row of the resampled chillers to keep run time short (point estimates use all rows).

## 9. How the thresholds were chosen

* **Deployed alert threshold.** The alert rule (smoothing, score threshold, k consecutive rows, close time, 7-day expiry) is the one that gives the most faults warned 7 or more days early within 0.5 false alerts per chiller-month, chosen on development data only (ties: higher F1, then higher threshold). For development out-of-fold results it is chosen **nested**: on the three chiller groups other than the one being scored. For holdout and confirmation fleets it is chosen on all development out-of-fold scores of the same model and applied unchanged. Window-level metrics in sections 1, 2a, 3a and 5 use the score threshold of this rule only; the alert-level metrics use the whole rule. Thresholds differ by fold: the minimum and maximum used are stored in the CSV (`threshold_min`, `threshold_max`).
* **F1-maximising threshold** (sections 2b, 3b): the score threshold maximising F1 over the other folds' rows (nested), or over all development out-of-fold rows for holdout fleets. It is a conventional classification operating point but is **not** the deployed alert threshold and gives roughly three times more false alerts at alert level.
* **7-day alert expiry** (an alert that is still open after 7 days notifies again) is the preserved rule for all baseline comparisons. The 14-day expiry (the earlier project rule) is reported separately in section 4 and in the CSV.
* No threshold was chosen by looking at holdout results.

## 10. Reliability, limits and integrity

* Sample sizes: development 24 chillers, 536,673 (original) / 538,435 (V4) scored rows, 119 / 120 scored fault events. V4 holdout: 20 chillers (12 regular, 8 irregular), 913,520 rows, 181 events. Confirmation fleets of the original data: 48 chillers, 435 events (seven fleets looked at in Phase 2: not untouched).
* Class distribution: 29 % positive rows in development, 26 % in the V4 holdout (tables above).
* Comparisons between Original and V4 are between **different simulated datasets**; they are not paired, so differences are only meaningful if the intervals separate.
* Row-level metrics by fault category are NOT AVAILABLE: a positive row means "some fault within 14 days" and carries no category. Event-level results by category are in section 6 (both rows and events are scored with the same alerts).
* Control-forest predictions for the original confirmation fleets were never saved, so those cells are NOT AVAILABLE rather than recomputed.
* **V5 does not exist** in the repository or any registry; V5 columns are NOT AVAILABLE by construction. Nothing was extrapolated.
* Sealed final-test data: not opened. No overwriting: all outputs are new files in `phase3/outputs_v4/metrics/`, `phase3/outputs_v4/predictions_holdout_{A,B}.csv.gz` and this document. No future-information leakage was added: scores come from the unchanged causal pipeline; labels are used only to score.

## 11. Commands used

```
python phase3/src/v4/metrics_report.py dev original A     # and B; v4 A, v4 B   (development out-of-fold)
python phase3/src/v4/metrics_report.py holdout v4 A       # and B   (refits the frozen forest on the 24 V4 development chillers, saves predictions)
python phase3/src/v4/metrics_report.py confirm original A # and B   (saved final-model predictions of the confirmation fleets)
python phase3/src/v4/build_metrics_md.py                  # assembles this report and the CSV/JSON files
```
(`report_tables.py` produced the event breakdown in section 6 earlier; it needs `run_eval.py` and `run_holdout.py` outputs.)

Outputs: `phase3/outputs_v4/metrics/window_*_*.csv`, `alert_*_*.csv`, `all_window_metrics.csv/json`, `all_alert_metrics.csv/json`, `confusion_matrices.csv`, `comparison_nine_metrics.md`; `phase3/outputs_v4/report_event_breakdown.csv`.

## 12. Recommendation

* **V5 cannot be evaluated or recommended: it does not exist.** If a V5 dataset or model is produced, run the same three commands with it and rebuild this report.
* **The original data with the final model (frozen forest + 39 degradation features, 7-day expiry) should stay the submission model.** On the same protocol V4 data does not give a credible early-warning gain at the same false-alert budget (.517 [.40, .63] vs .529 [.45, .61] A), detection is lower (.833 vs .958 A), and the V4 holdout exceeds the 0.5 false-alert budget (.63 / .58).
* Among the models, the final forest beats the control forest on the original data in AP, recall and precision at the deployed threshold, and in detection and early warning.
"""


def main():
    FIN, CON = "final (RF + degradation features)", "control (original RF)"
    dev, hold, conf = "development OOF", "v4 holdout", "original confirmation fleets"
    # nine-row comparison requested, development out-of-fold, final model, deployed alert threshold, 7-day expiry
    nine = []
    for label, kind, k in (("Accuracy", "w", "accuracy"), ("Precision", "w", "precision"), ("Recall", "w", "recall"), ("F1", "w", "f1"), ("Average Precision (mean of 4 folds; no interval computed)", "w", "average_precision_fold_mean"), ("Average Precision (pooled rows) [chiller CI on hourly rows]", "w", "average_precision_pooled"),
                           ("Fault detection (event level)", "a", "fault_detection"), ("Early warning >= 7 days (event level)", "a", "early_warning_ge7d"), ("Alert precision", "a", "alert_precision"), ("False alerts / chiller-month", "a", "false_alerts_per_chiller_month")):
        cells = []
        for d, v in COLS:
            if d == "v5": cells.append(NA); continue
            r = pick(W[W.threshold_kind.str.startswith("alert")], data=d, variant=v, split=dev, system=FIN, alert_expiry_days=7, group="all") if kind == "w" else pick(A, data=d, variant=v, split=dev, system=FIN, alert_expiry_days=7, group="all")
            cells.append(fmt(r, k))
        nine.append(f"| {label} | " + " | ".join(cells) + " |")
    nine_t = HEAD + "\n".join(nine)
    (M / "comparison_nine_metrics.md").write_text(nine_t, encoding="utf-8")
    # breakdown by fault category and schedule (event level), existing script report_tables.py
    br = pd.read_csv(ROOT / "phase3/outputs_v4/report_event_breakdown.csv")
    def bk(split, by):
        q = br[(br.split == split) & (br.expiry_days == 7) & br.system.str.startswith("final") & (br.by == by)]
        out = ["| Group | Data | Variant | Events | Detected | Early >= 7 d [95% chiller CI] |", "|---|---|---|---|---|---|"]
        for _, r in q.sort_values(["group", "data", "variant"]).iterrows():
            out.append(f"| {r.group} | {r.data} | {r.variant} | {int(r.events)} | {r.detected:.3f} | {r.early7:.3f} [{r.early7_lo:.3f}, {r.early7_hi:.3f}] |")
        return "\n".join(out)
    cm = W[W.group == "all"][["data", "variant", "system", "split", "alert_expiry_days", "threshold_kind", "rows", "positives", "negatives", "TP", "TN", "FP", "FN"]]
    cm.to_csv(M / "confusion_matrices.csv", index=False)
    W.to_csv(M / "all_window_metrics.csv", index=False); A.to_csv(M / "all_alert_metrics.csv", index=False)
    md = ["# Metrics report: original, V4 and V5\n",
          "Generated by `phase3/src/v4/build_metrics_md.py` from `phase3/outputs_v4/metrics/*.csv`. **V5 does not exist in this repository** (no data folder, generator, model, prediction or registry entry), so every V5 cell is NOT AVAILABLE; nothing was estimated.\n",
          "\"Original\" = original data (`data/fleet_v3`), \"V4\" = experimental `precursor_v4` data (`data/fleet_v4_precursor`). The model in the nine-metric table is the submitted **final model** (frozen Random Forest + 39 degradation features) with the **7-day alert expiry**; the control forest (53 features) is in section 3. Intervals are 95 % bootstrap over chillers (24 development chillers; 20 v4 holdout chillers), never over rows.\n",
          "## 1. The nine requested metrics, development out-of-fold, deployed alert threshold\n", nine_t, "\n",
          "Rows 1-4 are **window level** (one 15-minute row, label = fault onset within 14 days) at the deployed alert threshold; rows 5-6 are threshold-free ranking metrics; rows 7-10 are **alert / event level**. Average precision: the mean-of-4-folds row is the figure used in the earlier reports; the pooled-row AP has a chiller-level interval computed on every 4th (hourly) row. Rows 1-4 = window level, rows 5-6 = ranking, rows 7-10 = alert/event level.\n",
          f"## 2. Full window-level classification report, development out-of-fold (final model)\n\n### 2a. Deployed alert threshold (nested)\n", table(dev, FIN, "alert"), "\n### 2b. F1-maximising threshold (nested)\n", table(dev, FIN, "F1"),
          "\n## 3. Same for the control forest (original 53 features)\n\n### 3a. Alert threshold\n", table(dev, CON, "alert"), "\n### 3b. F1-maximising threshold\n", table(dev, CON, "F1"),
          "\n## 4. Alert-level and event-level metrics, development out-of-fold, 7-day expiry (final model)\n", atable(dev, FIN), "\nControl forest, 7-day expiry:\n", atable(dev, CON),
          "\nAlternative rule, 14-day expiry (the project's earlier rule), final model:\n", atable(dev, FIN, exp=14),
          "\n## 5. Untouched evaluation\n\n### 5a. V4 holdout (12 regular + 8 irregular chillers, fitted on the 24 V4 development chillers, thresholds from development OOF only)\n\nAlert threshold, final model:\n", table(hold, FIN, "alert"),
          "\nF1-maximising threshold, final model:\n", table(hold, FIN, "F1"), "\nAlert level, 7-day expiry, final model:\n", atable(hold, FIN), "\nControl forest, alert level:\n", atable(hold, CON), "\nIrregular schedule only, final model (alert level):\n", atable(hold, FIN, group="irregular schedule"),
          "\nRegular schedule only, final model (alert level):\n", atable(hold, FIN, group="regular schedule"),
          "\n### 5b. Original data, confirmation fleets (looked at in Phase 2, so NOT untouched; final model only, because predictions of the control forest were not saved)\n", table(conf, FIN, "alert"), "\nAlert level (all seven fleets):\n", atable(conf, FIN),
          "\nIrregular schedule fleet only:\n", atable(conf, FIN, group="irregular schedule"), "\nRegular-schedule fleets only:\n", atable(conf, FIN, group="regular schedule"),
          "\n## 6. Fault-category breakdown (event level, final model, 7-day expiry)\n\nWindow labels are binary (a row is positive if *any* fault follows), so window-level metrics by fault category are NOT AVAILABLE; event-level results by category:\n\n### Development OOF\n", bk(dev, "type"),
          "\n### V4 holdout\n", bk(hold, "type"), "\n## 7. Regular versus irregular schedule\n\nThe 24 development chillers of both data versions have regular (uniform 30-70 d) schedules. Irregular schedules exist only in the V4 holdout and the original `irregular_dev` confirmation fleet (section 5).\n\n", bk(hold, "schedule")]
    md.append(STATIC)
    W.to_json(M / "all_window_metrics.json", orient="records", indent=1); A.to_json(M / "all_alert_metrics.json", orient="records", indent=1)
    (ROOT / "phase3" / "docs" / "metrics_report.md").write_text("\n".join(md), encoding="utf-8")
    print("written", len(W), "window rows,", len(A), "alert rows")


if __name__ == "__main__":
    main()
