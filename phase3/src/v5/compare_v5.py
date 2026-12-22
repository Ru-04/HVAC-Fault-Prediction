"""Original vs V4 vs V5 comparison tables, built from saved metric files only (nothing is recomputed from the data here except the paired chiller bootstrap).

    python phase3/src/v5/compare_v5.py   ->  phase3/outputs_v5/comparison/*.csv and comparison.json

Populations differ and the tables say so: the Original and V4 numbers are on their own data; V5 numbers are on V5 data. The only like-for-like comparison is
paired_v5_vs_submitted.csv (same 20 V5 holdout chillers, two models).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V4M, V5M = ROOT / "phase3" / "outputs_v4" / "metrics", ROOT / "phase3" / "outputs_v5" / "metrics"
OUT = ROOT / "phase3" / "outputs_v5" / "comparison"
FINAL = "final"            # prefix of the final-design system label in all three metric sets
NA = "NOT AVAILABLE"
WINDOW_COLS = ["accuracy", "precision", "recall", "f1", "f2", "specificity", "fpr", "fnr", "average_precision_pooled", "average_precision_fold_mean", "roc_auc_pooled"]
ALERT_COLS = ["fault_events", "fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month"]
TARGETS = {"accuracy": (">", .80), "precision": (">", .75), "f1": (">", .60), "false_alerts_per_chiller_month": ("<=", .5)}


def pick(df, system_prefix, expiry=7, group="all", kind=None, split=None):
    m = df.system.str.startswith(system_prefix) & (df.alert_expiry_days == expiry) & (df.group == group)
    if kind is not None and "threshold_kind" in df:
        m &= df.threshold_kind.str.startswith(kind)
    if split is not None:
        m &= df.split == split
    rows = df[m]
    return rows.iloc[0] if len(rows) else None


def load_v4(kind):
    return pd.read_csv(V4M / f"all_{kind}_metrics.csv")


def v5(kind, tag, variant):
    return pd.read_csv(V5M / f"{kind}_{tag}_{variant}.csv")


def record(name, variant, window, alert):
    row = {"result": name, "variant": variant}
    for c in WINDOW_COLS:
        row[c] = float(window[c]) if window is not None and c in window and pd.notna(window[c]) else np.nan
    for c in ALERT_COLS:
        row[c] = float(alert[c]) if alert is not None and c in alert and pd.notna(alert[c]) else np.nan
    if window is not None:
        row.update({k: int(window[k]) for k in ("TP", "FP", "FN", "TN", "chillers")})
        for c in ("accuracy", "precision", "recall", "f1", "average_precision_pooled", "roc_auc_pooled"):
            row[f"{c}_ci"] = f"[{window.get(c + '_lo', np.nan):.3f}, {window.get(c + '_hi', np.nan):.3f}]"
    if alert is not None:
        for c in ("fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month"):
            row[f"{c}_ci"] = f"[{alert.get(c + '_lo', np.nan):.3f}, {alert.get(c + '_hi', np.nan):.3f}]"
    return row


def collect_all():
    """Every V5 window and alert row in one file each, plus the confusion matrices."""
    window, alert = [], []
    for kind, rows in (("window", window), ("alert", alert)):
        for path in sorted(V5M.glob(f"{kind}_*.csv")):
            tag = path.stem[len(kind) + 1:].rsplit("_", 1)[0]
            rows.append(pd.read_csv(path).assign(result_set=tag))
    window, alert = pd.concat(window), pd.concat(alert)
    window.to_csv(V5M / "all_window_metrics.csv", index=False)
    alert.to_csv(V5M / "all_alert_metrics.csv", index=False)
    window.to_json(V5M / "all_window_metrics.json", orient="records", indent=1)
    alert.to_json(V5M / "all_alert_metrics.json", orient="records", indent=1)
    cols = ["result_set", "variant", "system", "alert_expiry_days", "threshold_kind", "group", "chillers", "rows", "positives", "negatives", "prevalence", "TP", "FP", "FN", "TN", "threshold_min", "threshold_max"]
    window[cols].to_csv(V5M / "confusion_matrices.csv", index=False)
    assert ((window.TP + window.FP + window.FN + window.TN) == window.rows).all() and ((window.TP + window.FN) == window.positives).all()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    collect_all()
    w4, a4 = load_v4("window"), load_v4("alert")
    dev, hold = [], []
    for variant in ("A", "B"):
        for data in ("original", "v4"):
            w, a = w4[(w4.data == data) & (w4.variant == variant)], a4[(a4.data == data) & (a4.variant == variant)]
            dev.append(record(f"{data} (development out-of-fold)", variant, pick(w, FINAL, split="development OOF", kind="alert"), pick(a, FINAL, split="development OOF")))
        dev.append(record("v5 (development out-of-fold)", variant, pick(v5("window", "dev", variant), FINAL, kind="alert"), pick(v5("alert", "dev", variant), FINAL)))
        w, a = w4[(w4.data == "v4") & (w4.variant == variant)], a4[(a4.data == "v4") & (a4.variant == variant)]
        hold.append(record("v4 holdout (rule from development OOF)", variant, pick(w, FINAL, split="v4 holdout", kind="alert"), pick(a, FINAL, split="v4 holdout")))
        w, a = w4[(w4.data == "original") & (w4.variant == variant)], a4[(a4.data == "original") & (a4.variant == variant)]
        hold.append(record("original confirmation fleets (not independent: used in Phase 2)", variant, pick(w, FINAL, split="original confirmation fleets", kind="alert"), pick(a, FINAL, split="original confirmation fleets")))
        for source, name in (("validation", "v5 holdout (rule fitted on the V5 validation fleet)"), ("development_oof", "v5 holdout (rule from development OOF, like V4)")):
            w, a = v5("window", f"holdout_{source}", variant), v5("alert", f"holdout_{source}", variant)
            hold.append(record(name, variant, pick(w, FINAL, kind="alert"), pick(a, FINAL)))
            hold.append(record(name.replace("v5 holdout", "v5 holdout, control forest"), variant, pick(w, "control", kind="alert"), pick(a, "control")))
        w, a = v5("window", "holdout_original_model", variant), v5("alert", "holdout_original_model", variant)
        hold.append(record("submitted (Original) model applied unchanged to the V5 holdout", variant, pick(w, "submitted", kind="alert"), pick(a, "submitted")))
        w, a = v5("window", "validation", variant), v5("alert", "validation", variant)
        hold.append(record("v5 validation fleet (rule fitted on it: optimistic)", variant, pick(w, FINAL, kind="alert"), pick(a, FINAL)))
    pd.DataFrame(dev).to_csv(OUT / "comparison_development.csv", index=False)
    pd.DataFrame(hold).to_csv(OUT / "comparison_holdout.csv", index=False)

    # fault categories and schedules
    cats = []
    e4 = pd.read_csv(ROOT / "phase3" / "outputs_v4" / "report_events_all.csv")
    e4 = e4[e4.system.str.startswith(FINAL) & (e4.expiry_days == 7)]
    for variant in ("A", "B"):
        for data, split, frame in (("original", "development OOF", e4), ("v4", "development OOF", e4), ("v4", "v4 holdout", e4)):
            e = frame[(frame.data == data) & (frame.variant == variant) & (frame.split == split)]
            cats.append(("%s %s" % (data, split), variant, e))
        for tag, name in (("dev", "v5 development OOF"), ("holdout_validation", "v5 holdout (validation rule)"), ("holdout_development_oof", "v5 holdout (development-OOF rule)"), ("holdout_original_model", "submitted model on V5 holdout")):
            e = v5("events", tag, variant)
            prefix = "submitted" if tag == "holdout_original_model" else FINAL
            cats.append((name, variant, e[e.system.str.startswith(prefix) & (e.alert_expiry_days == 7)]))
    rows = []
    for name, variant, e in cats:
        for typ, g in list(e.groupby("type")) + [("all", e)]:
            rows.append({"result": name, "variant": variant, "fault_type": typ, "events": len(g), "detected": g.detected.mean(), "early_ge7d": g.early7.mean(),
                         "early_ge10d": g.lead_ge10.mean(), "alert_14_to_30d_before": g.alert_30d_before_ge14.mean()})
    pd.DataFrame(rows).to_csv(OUT / "category_breakdown.csv", index=False)

    # same 20 holdout chillers, V5-trained forest vs the submitted forest: whole-chiller bootstrap of the differences
    rng = np.random.default_rng(7)
    paired = []
    for variant in ("A", "B"):
        mine = v5("per_chiller", "holdout_validation", variant)
        mine = mine[mine.system.str.startswith(FINAL) & (mine.alert_expiry_days == 7)].set_index("chiller")
        theirs = v5("per_chiller", "holdout_original_model", variant)
        theirs = theirs[theirs.alert_expiry_days == 7].set_index("chiller").loc[mine.index]
        picks = rng.integers(0, len(mine), (2000, len(mine)))
        def measures(t, idx):
            s = t.iloc[idx.ravel()].assign(b=np.repeat(np.arange(len(idx)), idx.shape[1])).groupby("b")[["faults", "detected", "early", "false", "scored_rows"]].sum()
            return pd.DataFrame({"fault_detection": s.detected / s.faults, "early_warning_ge7d": s.early / s.faults, "false_alerts_per_chiller_month": s["false"] / (s.scored_rows / 96 / 30.44)})
        a, b = measures(mine, picks), measures(theirs, picks)
        point_a, point_b = measures(mine, np.arange(len(mine))[None, :]).iloc[0], measures(theirs, np.arange(len(mine))[None, :]).iloc[0]
        for m in a.columns:
            d = a[m] - b[m]
            paired.append({"variant": variant, "metric": m, "v5_model": point_a[m], "submitted_model": point_b[m], "difference": point_a[m] - point_b[m], "diff_lo": d.quantile(.025), "diff_hi": d.quantile(.975), "chillers": len(mine)})
    pd.DataFrame(paired).to_csv(OUT / "paired_v5_vs_submitted.csv", index=False)

    # target scorecard
    score = []
    sources = [("v5 development OOF", "A", dev[2]), ("v5 development OOF", "B", dev[5])]
    for r in hold:
        if r["result"].startswith("v5 holdout (") and "control" not in r["result"]:
            sources.append((r["result"], r["variant"], r))
    reference = {r["variant"]: r for r in dev if r["result"].startswith("original")}
    for name, variant, r in sources:
        row = {"result": name, "variant": variant}
        for m, (op, limit) in TARGETS.items():
            row[m] = r[m]; row[m + "_target"] = f"{op} {limit}"; row[m + "_met"] = bool(r[m] > limit if op == ">" else r[m] <= limit)
        det_limit = .95 if variant == "A" else .85
        row.update({"fault_detection": r["fault_detection"], "fault_detection_target": f"> {det_limit}", "fault_detection_met": bool(r["fault_detection"] > det_limit)})
        ref = reference[variant]
        row.update({"early_warning_ge7d": r["early_warning_ge7d"], "early_warning_original_reference": ref["early_warning_ge7d"], "early_warning_improved_vs_original": bool(r["early_warning_ge7d"] > ref["early_warning_ge7d"])})
        ap = r["average_precision_fold_mean"] if pd.notna(r["average_precision_fold_mean"]) else r["average_precision_pooled"]
        ref_ap = ref["average_precision_fold_mean"]
        row.update({"average_precision": ap, "average_precision_original_reference": ref_ap, "average_precision_not_worse": bool(ap >= ref_ap - 1e-9),
                    "ap_kind": "fold mean" if pd.notna(r["average_precision_fold_mean"]) else "pooled (holdout; the reference is the fold mean, pooled is about .002 lower)"})
        score.append(row)
    pd.DataFrame(score).to_csv(OUT / "target_scorecard.csv", index=False)
    print(pd.DataFrame(dev)[["result", "variant", "accuracy", "precision", "recall", "f1", "average_precision_fold_mean", "fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month"]].round(3).to_string(index=False))
    print(pd.DataFrame(hold)[["result", "variant", "accuracy", "precision", "recall", "f1", "average_precision_pooled", "fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month"]].round(3).to_string(index=False))
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
