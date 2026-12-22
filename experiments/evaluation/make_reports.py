"""Build docs/improvement/model_comparison.md and acceptance_criteria.md from the saved metrics only (no number is typed by hand).
   python experiments/evaluation/make_reports.py"""
import json
from pathlib import Path
import sys
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/training"))
from phase2 import criteria as C
import matrix
MET = ROOT / "outputs/exp/metrics"; DOC = ROOT / "docs/improvement"
NAME = {"rf": "Random Forest", "xgb": "XGBoost", "lr": "Logistic regression", "lstm": "LSTM", "hybrid_rf_calendar": "RF + days since last fault", "calendar": "Rule: days since last fault"}
MODELS = ["lr", "rf", "xgb", "lstm", "hybrid_rf_calendar"]

def read(name):
    p = MET / name
    return pd.read_csv(p) if p.exists() else None

def nice(n):
    orig = n.startswith("original_"); b = n.replace("original_", "").replace("rule_", "")
    b = b.rsplit("_h", 1)[0] if b.rsplit("_h", 1)[-1].isdigit() else b
    return ("Original " if orig else "") + NAME.get(b, "Rule: " + b)

def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    return out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]

f2 = lambda x: "–" if x is None or pd.isna(x) else f"{x:.2f}"
f3 = lambda x: "–" if x is None or pd.isna(x) else f"{x:.3f}"
pc = lambda x: "–" if x is None or pd.isna(x) else f"{x:.0%}"

def dev_rows():
    lines = ["## 1. Development: row level (protocol P, mean of 4 folds, unseen chillers + later time)", ""]
    for v in "AB":
        d = read(f"horizon_perfold_{v}.csv")
        if d is None: continue
        g = d.groupby(["name", "h"]).agg(ap=("ap", "mean"), lift=("lift", "mean"), auc=("auc", "mean"), lo=("lift", "min"), hi=("lift", "max")).reset_index()
        for h in (14, 7, 3):
            x = g[g.h == h].sort_values("ap", ascending=False)
            lines += [f"### Variant {v}, {h}-day horizon", ""] + table([[nice(r["name"]), f3(r.ap), f3(r.ap - r.lift), f3(r.lift), f"{r.lo:.3f}–{r.hi:.3f}", f3(r.auc)] for _, r in x.iterrows()],
                                                              ["Approach", "AP", "No-skill AP", "Lift", "Fold range of lift", "ROC-AUC"]) + [""]
    return lines

def dev_events():
    lines = ["## 2. Development: event level (nested operating points)", ""]
    for v in "AB":
        d = read(f"dev_criteria_{v}_events.csv")
        if d is None: continue
        x = d[d.h == 14].sort_values(["budget", "early_share"], ascending=[True, False])
        lines += [f"### Variant {v}, 14 days", ""] + table([[r.budget, nice(r.candidate), int(r.events), int(r.detected), int(r.early), int(r.missed), f"{pc(r.early_share)} ({pc(r.early_share_p5)}–{pc(r.early_share_p95)})",
                                                           f2(r.fa_per_chiller_month), int(r.duplicate_alerts)] for r in x.itertuples()],
                                                          ["FA budget", "Approach", "Faults", "Detected", "Early (≥7 d)", "Missed", "Early share (90% CI)", "FA/chiller-month", "Duplicates"]) + [""]
    return lines

def ablations():
    lines = ["## 3. What did and did not help (development)", ""]
    for v in "AB":
        d = read(f"s1_featureset_{v}.csv")
        if d is not None: lines += [f"### Feature sets, variant {v} (mean lift over LR, RF, XGBoost)", ""] + table([[r.fs, int(r.n_features), f3(r.mean_lift)] for r in d.itertuples()], ["Set", "Features", "Mean lift"]) + [""]
        for name, what in ((f"s2_search_{v}.csv", "Hyper-parameter search"), (f"s2l_search_{v}.csv", "LSTM search")):
            d = read(name)
            if d is not None:
                g = d.groupby("kind").lift.agg(["count", "max", "min"])
                lines += [f"### {what}, variant {v}", ""] + table([[NAME[k], int(r["count"]), f3(r["max"]), f3(r["min"])] for k, r in g.iterrows()], ["Model", "Configurations", "Best lift", "Worst lift"]) + [""]
    rows = []
    for v in "AB":
        for p in sorted(MET.glob(f"calib_{v}_*.csv")):
            if "bins" in p.name: continue
            g = pd.read_csv(p).groupby("method")[["brier", "brier_constant", "ece"]].mean()
            k = p.name.split("_")[2]
            rows.append([v, NAME.get(k, k), f3(g.loc["raw", "brier"]), f3(g.loc["sigmoid", "brier"]), f3(g.loc["isotonic", "brier"]), f3(g.loc["raw", "brier_constant"]), f3(g.loc["raw", "ece"]), f3(g.loc["sigmoid", "ece"])])
    if rows: lines += ["### Probability calibration (nested; lower is better)", ""] + table(rows, ["Variant", "Model", "Brier raw", "Brier sigmoid", "Brier isotonic", "Brier constant", "ECE raw", "ECE sigmoid"]) + [""]
    return lines

def independent(sets, title, num):
    lines = [f"## {num}. {title}", ""]
    for s in sets:
        for v in "AB":
            d = read(f"frozen_{s}_{v}_summary.csv")
            if d is None: continue
            row = d[d.budget.isna()].set_index("candidate"); ev = d[d.budget == 0.5].set_index("candidate")
            for h in (14, 7, 3):
                names = [n for n in row.index if row.loc[n, "h"] == h]
                names = sorted(names, key=lambda n: -row.loc[n, "ap"])
                out = []
                for n in names:
                    r, e = row.loc[n], ev.loc[n]
                    brier = r.get("cal_brier", np.nan); brier = brier if not pd.isna(brier) else r.get("raw_brier", np.nan)
                    out.append([nice(n), f3(r.ap), f3(r.prevalence), f2(e.precision), f2(e.recall), f2(e.f1), f3(r.auc), f3(brier), int(e.alerts), f"{int(e.detected)}/{int(e.events)}", int(e.missed),
                                f"{int(e.early)} ({pc(e.early_share)})", f2(e.fa_per_chiller_month), f2(e.fa_per_chiller_month_calendar), f2(e.mean_lead_days)])
                lines += [f"### {s}, variant {v}, {h}-day horizon (frozen models and thresholds, 0.5 false-alert budget set on development)", ""] + table(out,
                          ["Approach", "AP", "No-skill AP", "Precision", "Recall", "F1", "ROC-AUC", "Brier", "Alerts", "Detected", "Missed", "Early warnings", "FA/chiller-month (scored time)", "FA (calendar time)", "Mean lead (d)"]) + [""]
    return lines

def fault_types():
    lines = ["## 6. Sealed tests by fault type (14 days, 0.5 budget)", ""]
    any_ = False
    for s in ("final_test", "final_test_irregular"):
        for v in "AB":
            d = read(f"frozen_{s}_{v}_events.csv")
            if d is None: continue
            any_ = True
            d = d[(d.h == 14) & (d.budget == 0.5)]
            g = d.groupby(["candidate", "fault_type"]).early.agg(["sum", "count"]).reset_index()
            lines += [f"### {s}, variant {v}", ""] + table([[nice(r.candidate), r.fault_type, f"{int(r['sum'])}/{int(r['count'])}"] for _, r in g.iterrows()], ["Approach", "Fault type", "Early / faults"]) + [""]
    return lines if any_ else lines + ["Not available: the sealed sets have not been evaluated.", ""]

def timing():
    lines = ["## 7. Training and scoring time (this machine)", ""]
    rows = []
    for v in "AB":
        for p in sorted((ROOT / "outputs/exp/models" / v).glob("train_log_*.json")):
            j = json.loads(p.read_text()); rows.append([v, NAME.get(j["kind"], j["kind"]), j["h"], f"{j['train_s']:.0f}", f"{j['n_train']:,}", j["n_features"]])
    lines += table(rows, ["Variant", "Model", "Horizon", "Training s", "Training rows*", "Features"]) + ["",
             "\\* XGBoost: the count includes the rows of the three inner early-stopping chillers, which are not used to fit the trees.", ""]
    d = read("frozen_final_test_A_timing.csv")
    if d is not None: lines += table([[r.model, f"{r.inference_s:.1f}", f"{int(r.rows):,}"] for r in d.itertuples()], ["Model (final test, variant A)", "Scoring s", "Rows"]) + [""]
    return lines

def csv_section(num, title, note, name, cols=None, fmt=3):
    lines = [f"## {num}. {title}", "", note, ""]
    any_ = False
    for v in "AB":
        d = read(name.format(v=v))
        if d is None: continue
        any_ = True
        d = d[cols] if cols else d
        rows = [[("–" if pd.isna(x) else (f"{x:.{fmt}f}" if isinstance(x, float) else x)) for x in r] for r in d.itertuples(index=False)]
        lines += ([f"### Variant {v}", ""] if "{v}" in name else []) + table(rows, list(d.columns)) + [""]
        if "{v}" not in name: break
    return lines if any_ else lines + ["Not available.", ""]

def grouped(num, title, note, name, keys, values):
    lines = [f"## {num}. {title}", "", note, ""]
    for v in "AB":
        d = read(name.format(v=v))
        if d is None: continue
        g = d.groupby(keys)[values].mean().reset_index()
        lines += [f"### Variant {v} (mean of 4 folds)", ""] + table([[f3(x) if isinstance(x, float) else x for x in r] for r in g.itertuples(index=False)], list(g.columns)) + [""]
    return lines

def seeds():
    lines = ["## 8. Variation between random seeds and between simulated fleets", ""]
    for v in "AB":
        d = read(f"seeds_model_{v}.csv")
        if d is None: continue
        g = d.groupby(["model", "seed"]).lift.mean().unstack()
        lines += [f"### Model seeds, variant {v} (development fold-mean lift, 14 days)", ""] + table(
            [[NAME.get(m, m)] + [f3(x) for x in r] + [f3(r.mean()), f3(r.std()), f3(r.max() - r.min())] for m, r in g.iterrows()],
            ["Model"] + [f"Seed {c}" for c in g.columns] + ["Mean", "SD", "Range"]) + [""]
    for v in "AB":
        sets = {s: read(f"frozen_{s}_{v}_summary.csv") for s in ("rep1", "rep2", "rep3")}
        if any(x is None for x in sets.values()): continue
        rows = []
        names = [n for n in sets["rep1"].candidate.unique() if n.endswith("_h14")]
        for n in names:
            ap = [float(x[(x.candidate == n) & x.budget.isna()].lift.iloc[0]) for x in sets.values()]
            es = [float(x[(x.candidate == n) & (x.budget == 0.5)].early_share.iloc[0]) for x in sets.values()]
            rows.append([nice(n)] + [f3(a) for a in ap] + [f3(np.mean(ap)), f3(np.std(ap, ddof=1)), f3(max(ap) - min(ap)), " / ".join(pc(e) for e in es)])
        lines += [f"### Three independent 8-chiller replicate fleets, variant {v} (frozen models, lift, 14 days)", ""] + table(rows,
                  ["Approach", "Fleet 1", "Fleet 2", "Fleet 3", "Mean", "SD", "Range", "Early share (fleets 1 / 2 / 3)"]) + [""]
    return lines

def extras():
    out = seeds()
    out += grouped(9, "New time versus new equipment", "One model per fold scored on its own chillers later in time, on unseen chillers in the training period, and on unseen chillers later. "
                   "Simulated chillers are drawn from one distribution and do not drift, so this cannot show how real equipment differs.", "generalisation_{v}.csv", ["model", "case"], ["lift", "auc", "prevalence"])
    out += grouped(10, "Training coverage of XGBoost and LSTM", "`registered` is the selected run; `all`/`full` use more of the training data. Retained: the registered runs.", "coverage_{v}.csv", ["run"], ["ap", "lift", "n_train", "train_s"])
    out += csv_section(11, "Model plus best sensor rule", "Planned ensemble; retained only if it gains at least 0.02 AP in at least 3 of 4 folds.", "rule_ensemble_{v}.csv",
                       ["model", "fold", "ml_weight", "ap_model", "ap_ensemble", "gain"])
    out += csv_section(12, "Days-since-last-fault rule when maintenance records arrive late (development)", "Delay = days between a fault and the moment it is on record.", "calendar_record_delay.csv")
    out += csv_section(13, "Predictability from the fault schedule alone (no sensor data)", "Simulated gap laws only, analysis seed; `AP_best_possible_from_days` uses the true hazard by days since the last onset.", "schedule_predictability.csv")
    return out

# ---------------------------------------------------------------- acceptance criteria (plan.md section 9)
BENCH = {"sensor_only": "Benchmark 1: simple sensor-based rules (this report's reading of the registered criteria)",
         "strict": "Benchmark 2: days-since-last-fault diagnostic (additional benchmark, decided after seeing development results)"}

def get(df, name, col, budget=None):
    if df is None: return np.nan
    x = df[(df.candidate == name) & (df.budget.isna() if budget is None else df.budget == budget)]
    return float(x[col].iloc[0]) if len(x) and col in x else np.nan

def op_row(df, name):
    return {k: get(df, name, k, 0.5) for k in ("early_share", "fa_per_chiller_month", "alerts")}

def show(x): return "pass" if x else "**fail**"

def dev_calibration(v, m, sel):
    """Criterion 6 on development: nested sigmoid Brier of the selected job; the hybrid is itself a logistic probability (raw)."""
    job = "ens__hyb_rf_cal" if m == "hybrid_rf_calendar" else matrix.jid(m, sel["lstm_featureset" if m == "lstm" else "featureset"], sel["best"][m], 14)
    d = read(f"calib_{v}_{job[:40]}.csv")
    if d is None: return False
    g = d.groupby("method")[["brier", "brier_constant"]].mean(); how = "raw" if m == "hybrid_rf_calendar" else "sigmoid"
    return C.calibration(g.loc[how, "brier"], g.loc[how, "brier_constant"])

def criteria():
    lines = ["# Acceptance criteria and verdicts", "",
             "Criteria fixed in `plan.md` section 9 before the development, stress and test data were generated; thresholds applied with no tolerance. A model has a *meaningful advantage* only if ALL hold on development AND on the sealed primary test.",
             "", "1. AP lift >= 0.15.", "2. 90 % chiller-bootstrap interval of AP(model) - AP(best simple rule) entirely above 0.",
             "3. At <= 0.5 false alerts per chiller-month (scored time), warns >= 7 days early for more faults than the best simple rule and for >= 50 % of faults. A model that raises no alert fails.",
             "4. Beats the best simple rule in >= 3 of 4 development folds and on the pilot replicate.", "5. Stress-set lift >= 50 % of the development lift.",
             "6. Leakage tests pass, and calibrated Brier <= constant-prevalence Brier.", "",
             "**About the benchmark.** The plan says the best simple rule is the one with the highest development AP but does not list which rules count; the days-since-last-fault rule appears in it only as a test of hypothesis H5. "
             "Both comparisons are therefore shown in full. Neither replaces the other.",
             "**Sealed tests.** Operating points are frozen from development, so the realised false-alert rate can exceed 0.5; that fails criterion 3. The irregular-schedule set is a secondary robustness test proposed after development results and does not replace the primary test.", ""]
    sel_all = json.loads((ROOT / "experiments/registry/selection.json").read_text())
    for v in "AB":
        boot, events, folds = read(f"dev_criteria_{v}_boot.csv"), read(f"dev_criteria_{v}_events.csv"), read(f"dev_criteria_{v}_folds.csv")
        if boot is None: continue
        per = read(f"horizon_perfold_{v}.csv"); d14 = per[per.h == 14]
        rules = d14[d14.kind == "rule"].groupby("name").ap.mean().sort_values(ascending=False)
        ref = {"sensor_only": [n for n in rules.index if n != "calendar"][0], "strict": "calendar"}
        pilot, stress = (read(f"frozen_{s}_{v}_summary.csv") for s in ("pilot", "stress"))
        e = events[(events.h == 14) & (events.budget == 0.5)].set_index("candidate")
        for rk, rn in ref.items():
            cols = ["Model", "1 lift", "2 interval", "3 early warning", "4 folds+pilot", "5 stress", "6 calibration", "Fold wins", "AP difference [90 % CI]", "Early share", "FA/chiller-month"]
            dev_out, dev_res = [], {}
            for m in MODELS:
                b = boot[(boot.h == 14) & (boot.candidate == m) & (boot.ref_kind == rk)].iloc[0]
                fd = folds[(folds.h == 14) & (folds.candidate == m)]
                dev_lift = float(fd.ap.mean() - d14[d14.name == rn].apply(lambda r: r.ap - r.lift, axis=1).mean())
                wins = int(fd[f"wins_{rk}"].sum()); cn, rc = f"{m}_h14", f"rule_{rn}_h14"
                ok3, _ = C.early_warning(e.loc[m].to_dict(), e.loc[f"rule_{rn}"].to_dict())
                c = {"1": C.lift(dev_lift), "2": C.interval(b.diff_p5), "3": ok3, "4": C.folds_and_pilot(wins, get(pilot, cn, "ap"), get(pilot, rc, "ap")),
                     "5": C.stress(get(stress, cn, "lift"), dev_lift), "6": dev_calibration(v, m, sel_all[v])}
                dev_res[m] = c
                dev_out.append([NAME[m]] + [show(x) for x in c.values()] + [f"{wins}/4", f"{b.diff_point:+.3f} [{b.diff_p5:+.3f}, {b.diff_p95:+.3f}]",
                                f"{pc(e.loc[m, 'early_share'])} (rule {pc(e.loc[f'rule_{rn}', 'early_share'])})", f2(e.loc[m, "fa_per_chiller_month"])])
            lines += [f"## Variant {v} — {BENCH[rk]}", "", f"Rule: {nice('rule_' + rn)}.", "", "### Development", ""] + table(dev_out, cols) + [""]
            for set_name, title in (("final_test", "Sealed primary test (regular schedule)"), ("final_test_irregular", "Sealed secondary test (irregular schedule)")):
                final, fboot = read(f"frozen_{set_name}_{v}_summary.csv"), read(f"frozen_{set_name}_{v}_bootstrap.csv")
                if final is None:
                    lines += [f"### {title}", "", "Not evaluated: the set is sealed.", ""]
                    continue
                out = []
                for m in MODELS:
                    cn, rc = f"{m}_h14", f"rule_{rn}_h14"
                    fb = fboot[(fboot.h == 14) & (fboot.candidate == cn) & (fboot.ref_kind == rk)]
                    ok3, why = C.early_warning(op_row(final, cn), op_row(final, rc))
                    kind = "raw" if m == "hybrid_rf_calendar" else "cal"
                    c = {"1": C.lift(get(final, cn, "lift")), "2": C.interval(fb.diff_p5.iloc[0] if len(fb) else None), "3": ok3,
                         "6": C.calibration(get(final, cn, f"{kind}_brier"), get(final, cn, f"{kind}_brier_constant"))}
                    out.append([NAME[m]] + [show(x) for x in c.values()] + [f"{fb.diff_point.iloc[0]:+.3f} [{fb.diff_p5.iloc[0]:+.3f}, {fb.diff_p95.iloc[0]:+.3f}]" if len(fb) else "–",
                                f"{pc(get(final, cn, 'early_share', 0.5))} (rule {pc(get(final, rc, 'early_share', 0.5))})", f2(get(final, cn, "fa_per_chiller_month", 0.5)), "; ".join(why) or "–",
                                C.verdict(dev_res[m], c)])
                lines += [f"### {title}", ""] + table(out, ["Model", "1 lift", "2 interval", "3 early warning", "6 calibration", "AP difference [90 % CI]", "Early share", "FA/chiller-month", "Why 3 failed", "Verdict with development"]) + [""]
        if stress is not None and pilot is not None:
            out = [[NAME[m], f3(get(stress, f"{m}_h14", "lift")), f3(get(pilot, f"{m}_h14", "lift")), pc(get(stress, f"{m}_h14", "lift") / get(pilot, f"{m}_h14", "lift"))] for m in MODELS]
            lines += [f"## Variant {v} — stress lift compared with the pilot replicate (reported separately; development is the primary reference)", ""] + table(out, ["Model", "Stress lift", "Pilot lift", "Stress / pilot"]) + [""]
    lines += ["Criterion 6 also requires the leakage tests: see `leakage_audit.md` and the test run recorded in `handover.md`.", ""]
    return lines

def main():
    head = ["# Model comparison (Phase 2)", "", "All data are synthetic. Scores on different datasets are not comparable with each other; in particular none of these are comparable with the original Phase-1 test scores.",
            "The only like-for-like comparison of original and new approaches is on the same Phase-2 chillers (sections 4 and 5).", ""]
    body = head + dev_rows() + dev_events() + ablations() + independent(["pilot", "stress", "memoryless", "irregular_dev"], "Independent development-side sets", 4) \
        + independent(["final_test", "final_test_irregular"], "Sealed tests (single evaluation)", 5) + fault_types() + timing() + extras()
    (DOC / "model_comparison.md").write_text("\n".join(body), encoding="utf-8")
    (DOC / "acceptance_criteria.md").write_text("\n".join(criteria()), encoding="utf-8")
    print("written model_comparison.md, acceptance_criteria.md")

if __name__ == "__main__":
    main()
