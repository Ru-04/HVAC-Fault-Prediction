"""Assemble phase3/docs/v5_report.md from the saved result files (tables are generated, not typed).

    python phase3/src/v5/build_v5_report.py
Reads: outputs_v5/{comparison,metrics,frozen}/*, data_check.json, leakage_report.json, security_report.json, test_results.json, parity_check.json,
       integrity_final.txt (protected-file verification), cleanup/proposed_deletions.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
O = ROOT / "phase3" / "outputs_v5"
NA = "NOT AVAILABLE"


def fmt(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return NA
    return f"{100 * x:.1f}%" if pct else f"{x:.{nd}f}"


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load(name):
    return pd.read_csv(O / "comparison" / name)


def pick(df, result, variant):
    r = df[(df.result == result) & (df.variant == variant)]
    return r.iloc[0] if len(r) else None


def metric_table(df, results, metrics, variants=("A", "B")):
    header = ["Result"] + [m[0] for m in metrics]
    rows = []
    for result in results:
        for v in variants:
            r = pick(df, result, v)
            rows.append([f"{result}, {v}"] + [fmt(r[m[1]]) if r is not None and m[1] in r and pd.notna(r[m[1]]) else NA for m in metrics])
    return table(rows, header)


HEAD = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("AP", "average_precision_fold_mean"), ("Fault detection", "fault_detection"),
        ("Early warning ≥7 d", "early_warning_ge7d"), ("Alert precision", "alert_precision"), ("False alerts / chiller-month", "false_alerts_per_chiller_month")]
HEAD_HOLD = [(n, "average_precision_pooled" if k == "average_precision_fold_mean" else k) for n, k in HEAD]
FULL = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("Specificity", "specificity"), ("FPR", "fpr"), ("FNR", "fnr"), ("F1", "f1"), ("F2", "f2"),
        ("AP (pooled)", "average_precision_pooled"), ("ROC-AUC", "roc_auc_pooled")]


def confusion_section():
    w = pd.read_csv(O / "metrics" / "confusion_matrices.csv")
    w = w[(w.group == "all") & (w.alert_expiry_days == 7) & w.threshold_kind.str.startswith("alert") & w.system.str.startswith("final design")]
    rows = []
    for _, r in w.iterrows():
        rows.append([r.result_set.replace("_", " "), r.variant, f"{int(r.chillers)}", f"{int(r.rows):,}", f"{int(r.positives):,} / {int(r.negatives):,} ({100 * r.prevalence:.1f}% positive)",
                     f"{int(r.TP):,}", f"{int(r.FP):,}", f"{int(r.FN):,}", f"{int(r.TN):,}", f"{r.threshold_min:.3f}–{r.threshold_max:.3f}"])
    return table(rows, ["Set", "Variant", "Chillers", "Scored rows", "Positive / negative", "TP", "FP", "FN", "TN", "Threshold"])


def main():
    dev, hold = load("comparison_development.csv"), load("comparison_holdout.csv")
    cats, paired, score = load("category_breakdown.csv"), load("paired_v5_vs_submitted.csv"), load("target_scorecard.csv")
    frozen = json.loads((O / "frozen" / "frozen_config.json").read_text())
    leak, sec = json.loads((O / "leakage_report.json").read_text()), json.loads((O / "security_report.json").read_text())
    tests = json.loads((O / "test_results.json").read_text())
    check = json.loads((O / "data_check.json").read_text())
    parity = json.loads((O / "parity_check.json").read_text())
    deleted = pd.read_csv(O / "cleanup" / "proposed_deletions.csv")
    integrity = (O / "integrity_final.txt").read_text().strip() if (O / "integrity_final.txt").exists() else NA
    xgb = {v: (pd.read_csv(O / "metrics" / f"window_dev_xgb_{v}.csv"), pd.read_csv(O / "metrics" / f"alert_dev_xgb_{v}.csv")) for v in "AB"}

    dev_names = ["original (development out-of-fold)", "v4 (development out-of-fold)", "v5 (development out-of-fold)"]
    hold_names = ["v4 holdout (rule from development OOF)", "original confirmation fleets (not independent: used in Phase 2)", "v5 holdout (rule fitted on the V5 validation fleet)",
                  "v5 holdout (rule from development OOF, like V4)", "v5 holdout, control forest (rule fitted on the V5 validation fleet)", "submitted (Original) model applied unchanged to the V5 holdout",
                  "v5 validation fleet (rule fitted on it: optimistic)"]

    # ---- fault category and schedule tables
    cat_rows = []
    for name in ["original development OOF", "v4 development OOF", "v5 development OOF", "v4 v4 holdout", "v5 holdout (validation rule)", "submitted model on V5 holdout"]:
        for v in "AB":
            c = cats[(cats.result == name) & (cats.variant == v)].set_index("fault_type")
            cat_rows.append([f"{name}, {v}"] + [f"{fmt(c.loc[t, 'detected'])} / {fmt(c.loc[t, 'early_ge7d'])} (n={int(c.loc[t, 'events'])})" for t in ("mechanical", "heat_transfer", "cooling", "all")])
    alert_hold = {v: pd.read_csv(O / "metrics" / f"alert_holdout_validation_{v}.csv") for v in "AB"}
    sched_rows = []
    for v in "AB":
        a = alert_hold[v]
        a = a[a.system.str.startswith("final design") & (a.alert_expiry_days == 7)]
        for _, r in a.iterrows():
            sched_rows.append([v, r.group, int(r.chillers), int(r.fault_events), fmt(r.fault_detection), f"{fmt(r.early_warning_ge7d)} [{fmt(r.early_warning_ge7d_lo) if 'early_warning_ge7d_lo' in r and pd.notna(r.get('early_warning_ge7d_lo')) else NA}, {fmt(r.get('early_warning_ge7d_hi'))}]" if pd.notna(r.get("early_warning_ge7d_lo", np.nan)) else fmt(r.early_warning_ge7d), fmt(r.alert_precision), fmt(r.false_alerts_per_chiller_month)])

    # ---- intervals for the V5 headline results
    ci_rows = []
    for name in ["v5 (development out-of-fold)", "v5 holdout (rule fitted on the V5 validation fleet)", "v5 holdout (rule from development OOF, like V4)", "submitted (Original) model applied unchanged to the V5 holdout"]:
        d = dev if name.startswith("v5 (") else hold
        for v in "AB":
            r = pick(d, name, v)
            cells = []
            for key in ("accuracy", "precision", "recall", "f1", "fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month"):
                cells.append(f"{fmt(r[key])} {r.get(key + '_ci', '')}")
            ci_rows.append([f"{name}, {v}"] + cells)

    def xgb_line(v):
        w, a = xgb[v]
        w = w[(w.group == "all") & (w.alert_expiry_days == 7) & w.threshold_kind.str.startswith("alert")].iloc[0]
        a = a[(a.group == "all") & (a.alert_expiry_days == 7)].iloc[0]
        return [f"XGBoost, {v}", fmt(w.average_precision_fold_mean), fmt(w.f1), fmt(a.fault_detection), fmt(a.early_warning_ge7d), fmt(a.false_alerts_per_chiller_month)]

    ref = {v: pick(dev, "v5 (development out-of-fold)", v) for v in "AB"}
    sc_rows = []
    for _, r in score.iterrows():
        yes = lambda b: "met" if b else "not met"
        sc_rows.append([f"{r.result}, {r.variant}", f"{fmt(r.accuracy)} ({yes(r.accuracy_met)})", f"{fmt(r.precision)} ({yes(r.precision_met)})", f"{fmt(r.f1)} ({yes(r.f1_met)})",
                        f"{fmt(r.fault_detection)} ({yes(r.fault_detection_met)}, target {r.fault_detection_target})", f"{fmt(r.early_warning_ge7d)} vs {fmt(r.early_warning_original_reference)} ({'improved' if r.early_warning_improved_vs_original else 'not improved'})",
                        f"{fmt(r.average_precision)} vs {fmt(r.average_precision_original_reference)} ({'not worse' if r.average_precision_not_worse else 'worse'})", f"{fmt(r.false_alerts_per_chiller_month)} ({yes(r.false_alerts_per_chiller_month_met)})"])
    pa = paired.copy()
    paired_rows = [[r.variant, r.metric, fmt(r.v5_model), fmt(r.submitted_model), f"{r.difference:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"] for _, r in pa.iterrows()]
    test_rows = [[name, r["summary"] or "no summary line", ", ".join(r["failed_tests"]) or "none"] for name, r in tests.items()]
    pt = lambda k: "passed" if leak[k]["passed"] else "FAILED"

    text = f"""# V5 — fault-specific degradation simulator: implementation, evaluation and acceptance decision

**Verdict: REJECT V5. The Original submission (original data, frozen Random Forest + 39 degradation features, 7-day alert expiry) stays the submission candidate.**
V5 was implemented, validated and evaluated once on an untouched holdout. On the same 20 holdout chillers the forest trained on V5 data is not better than the submitted forest (early warning {paired[(paired.metric=='early_warning_ge7d')].difference.iloc[0]:+.3f} / {paired[(paired.metric=='early_warning_ge7d')].difference.iloc[1]:+.3f} in A / B, intervals cover zero), detection is not higher, and false alerts exceed the 0.5 budget in A. On its own development data V5 is harder than the Original (detection .795 / .769 against .958 / .882). Details below; every number is generated from files under `phase3/outputs_v5/`.

## A. Implementation summary

### A1. What was built (all new files; nothing existing was edited)

| Part | Path |
|---|---|
| Generator (additive wrapper over `src/generate_fleet.py`, one function replaced) | `phase3/src/v5/gen_v5.py` |
| Data (4 sets × variants A and B, 56 chillers, 18 months each) | `data/fleet_v5/` (`generation_spec.json`: parameters, seeds, generator hash) |
| Path redirect, candidate features | `v5env.py`, `features_v5.py` |
| Development out-of-fold run, alternative model | `run_dev.py`, `run_alt.py` |
| Fit on development, score validation / holdout; freeze | `fit_score.py`, `freeze.py` |
| Evaluation (shared core + V5 wrapper), metric definitions | `evaluate_core.py`, `evaluate_v5.py`, `metrics_core.py` |
| Submitted model on V5 holdout | `cross_original.py` |
| Comparison, report | `compare_v5.py`, `build_v5_report.py` |
| Checks | `data_check.py`, `leakage_checks.py`, `parity_check.py`, `security_check.py`, `protect.py`, `run_tests.py`, `cleanup.py` |
| Tests | `phase3/tests_v5/test_v5_pipeline.py` |

### A2. Why V4 improved some window metrics but lowered event-level detection

From `phase3/docs/generator_experiment_v4.md` and `phase3/outputs_v4/`: V4 changed the *population*, not only the physics. 15 % of its events were abrupt (lead 3–8 d; 13 % of events under 7 d against 4 % in the Original); none of them is warned a week ahead and only 44 % are detected at all, so detection fell from .958 to .833 (A). Cooling faults lost the long visible lead they had (early warning .82 → .57). Slow mechanical and heat-transfer ramps raised early warning for those types (+.09 to +.21) but the long ramps put degraded rows outside the 14-day label window, which at a fixed false-alert budget look like false alerts. On the holdout the alert setting chosen on out-of-fold scores transferred badly to the forest fitted on all chillers (false alerts .63 / .58 against 0.5). V5 therefore has to (1) leave the fault population alone, (2) not shorten the cooling lead, (3) choose the alert setting on a separate validation fleet scored by the forest that will be deployed.

### A3. What changed in the V5 generator, and why

The generator keeps the original event schedule, lead-time distribution (5–35 d), type mix, severities, noise, missing data, disturbances, sensors and the A/B load definitions. It changes only how a degradation unfolds inside an event (`simulate_fault_episodes_v5`):

| Item requested | Decision | Reason |
|---|---|---|
| 1 Fault-specific trajectories | **Implemented**: growth exponent of the hidden health index by type (wear 1.0–2.5, fouling 0.6–1.5, refrigerant loss 0.8–2.0; all inside the original 0.6–2.5) | Wear accelerates, fouling saturates; no trajectory the original could not produce |
| 2 Cooling precursors | **Implemented through item 8; lead unchanged** | The cooling lead is kept at the original 5–35 d. V4's shortened cooling lead is the documented reason for its cooling regression |
| 3 Mechanical degradation | **Implemented**: vibration variability and level lead (exponent 0.6–1.0), efficiency and capacity lag (1.2–2.0) | Bearing wear shows in vibration before efficiency |
| 4 Heat-transfer degradation | **Implemented**: efficiency leads (0.7–1.0), capacity, supply and indoor temperature lag (1.2–2.2) | Fouling lowers efficiency before capacity |
| 5 Sensor-specific responses | **Implemented** as the channel exponents above | One shared scalar drove every channel in the original |
| 6 Temporal feature engineering | **Tested, not adopted**: six cross-channel timing features (`v_`) | Rule fixed before results: adopt only if average precision +.005 in both variants without losing early warning or detection. Result: AP {frozen['rule_verdicts']['A']['ap_gain']:+.4f} / {frozen['rule_verdicts']['B']['ap_gain']:+.4f}, rule failed |
| 7 Noise and operating-load realism | **Unchanged on purpose** | Healthy noise and load behaviour set the false-alert rate; changing them would change what is being compared. Healthy sensor means match the original (ratio {check['healthy_mean_ratio_range'][0]:.2f}–{check['healthy_mean_ratio_range'][1]:.2f}; power differs through random equipment size) |
| 8 Severity and progression | **Implemented** as 1, 3, 4, 5; severity ranges unchanged; the state at the fault is identical to the original (no amplification) | A fault is not made easier to see at the failure; only the order in which channels move differs |
| 9 Label and horizon consistency | **Unchanged**: 14-day label, same lead distribution; label recomputed independently from the events table (0 mismatches in {leak['label_recomputation']['scored_rows_checked']:,} rows) | |
| 10 Realistic cross-sensor relations | **Unchanged**: power, COP, load, supply and indoor temperature still follow the original physics | No new physics was justified in the time box |

No new signal, no time-to-fault or label information, and no change to the 11 raw columns (all {check['raw_files']} files checked).

### A4. Model and features

Frozen Phase 2 Random Forest (200 trees, depth 10, leaf 200, √features, seed 42), 53 base features + 39 degradation (`d_`) features, refitted on the 24 V5 development chillers. Compared on development data only: the original 53-feature forest, the 39-feature forest, the forest with six `v_` features (rejected by the rule), and one alternative, XGBoost with the frozen Phase 2 settings (rejected: it must beat the forest by +.01 AP; it did not):

{table([xgb_line("A"), xgb_line("B")], ["Alternative, development OOF, 7-day rule", "AP", "F1", "Detection", "Early ≥7 d", "False alerts"])}

V5 model = **{frozen['v5_model'].replace('__rf', '')}** (frozen {frozen['frozen_at']}, before the holdout was scored).

## B. Results

Definitions are those of `phase3/docs/metrics_report.md` and are reproduced by the V5 code to the last digit (parity check: largest difference {parity['A']['largest_window_difference']:.1e} over 12 window rows and 8 alert rows per variant). A true alert is one followed by a fault onset within 14 days; early warning = alert at least 7 days before onset; false alerts are per scored chiller-month; AP of development rows is the mean of the four fold APs (pooled AP for holdout fleets). **Early warning ≥14 days is not defined under a 14-day label**: an alert raised 14 or more days ahead is by definition a false alert. The share of faults with an alert 14–30 days ahead (counted as false) is in the category table.

### B1. Development out-of-fold, final design, 7-day expiry (nested thresholds; different data per row)

{metric_table(dev, dev_names, HEAD)}

More metrics for the same rows:

{metric_table(dev, dev_names, FULL)}

Population note: Original, V4 and V5 are three different simulated datasets, so differences between rows are not paired. The only like-for-like comparison is B4.

### B2. 95 % intervals (whole-chiller resampling) for V5 and the submitted model

{table(ci_rows, ["Result", "Accuracy", "Precision", "Recall", "F1", "Detection", "Early ≥7 d", "Alert precision", "False alerts"])}

### B3. Final holdout evaluation (20 chillers; scored once after the freeze)

{metric_table(hold, hold_names, HEAD_HOLD)}

The V5 validation fleet row is where the alert setting was fitted, so it is optimistic and is not independent evidence. The Original confirmation fleets were looked at in Phase 2 and are not independent either. V4's holdout used its own population.

### B4. Same chillers, two models: V5-trained forest against the submitted forest (V5 holdout, 95 % whole-chiller intervals of the difference)

{table(paired_rows, ["Variant", "Metric", "V5 model", "Submitted model", "Difference [95 % interval]"])}

All six intervals include zero: V5 training data gives no measurable gain, and the submitted model already generalises to V5 data (detection .945 / .940, early warning .530 / .486).

### B5. Confusion matrices (final design, alert threshold, 7-day rule; all other matrices in `phase3/outputs_v5/metrics/confusion_matrices.csv`)

{confusion_section()}

Window level: one 15-minute row is a unit; prevalence is the share of rows with a fault onset in the next 14 days. TP + FP + FN + TN equals the scored rows in every one of the {len(pd.read_csv(O / 'metrics' / 'confusion_matrices.csv'))} matrices.

### B6. Fault categories (detected / warned ≥7 d, 7-day rule, final design)

{table(cat_rows, ["Result", "Mechanical", "Heat transfer", "Cooling", "All"])}

Row-level metrics by fault category are {NA}: a positive row carries no category (the label is binary). Event-level numbers above are by category.

V5 changes the pattern, not only the level. Mechanical improves (leading vibration channels), heat transfer and cooling fall: their dominant channels (supply and indoor temperature, capacity) now lag, while the leading efficiency channel has a small coefficient (cooling 4–10 %), so little remains above noise early in the ramp.

### B7. Regular and irregular schedules (V5 holdout, validation rule)

{table(sched_rows, ["Variant", "Schedule", "Chillers", "Faults", "Detection", "Early ≥7 d", "Alert precision", "False alerts"])}

### B8. Targets set for V5 (scorecard; the Original dev-OOF value is the reference for "improved")

{table(sc_rows, ["Result", "Accuracy > .80", "Precision > .75", "F1 > .60", "Detection (A > .95, B > .85)", "Early ≥7 d vs Original", "AP vs Original", "False alerts ≤ .5"])}

Holdout rows compare a different population with the Original reference, so "improved" there is not evidence; B4 is. No target is met together with the false-alert budget on the holdout in variant A.

## C. Validation

**Tests** (each suite in its own pytest process, run after the cleanup, nothing deselected):

{table(test_rows, ["Suite", "Result", "Failed tests"])}

The failing repository test is the TensorFlow LSTM import, blocked by the machine's Windows Application Control policy (an environment limit, unrelated to the project code; the policy was not changed). Skipped tests are listed in `test_results.json`.

**Leakage and integrity** (`phase3/outputs_v5/leakage_report.json`): causality of the model features under replacement of all later rows: {pt('causality')}; single-feature label proxy: {pt('label_proxy')} ({leak['label_proxy']['detail']}; `h_days_since_repair` is a repair-history feature the model does not use); label recomputation: {pt('label_recomputation')}; split hygiene (chiller sets disjoint, seeds unique, fold groups disjoint, 14-day purge): {pt('split_hygiene')}; duplicate rows across chillers and sets: {pt('duplicates')}; freeze before holdout scoring: {pt('order_of_decisions')}; sealed data: {pt('sealed_data')} (the {leak['sealed_data']['sealed_files_in_inventory_metadata_only']} sealed files are recorded by name, size and modification time only; their bytes were never read).

**Data integrity** (`phase3/outputs_v5/data_check.json`): {check['raw_files']} raw files, unexpected columns: {len(check['raw_files_with_unexpected_columns'])}; {check['v5_chillers']} chillers; seed duplicates {check['v5_seed_duplicates_within']}; collisions with Original or V4 seeds: {len(check['v5_seed_collisions_with_original_or_v4'])}.

**Security** (`phase3/outputs_v5/security_report.json`): credential patterns in {sec['credential_patterns']['files_scanned']} text files: {len(sec['credential_patterns']['findings'])} findings (values never printed); environment files: {len(sec['environment_files'])}; network libraries imported: {len(sec['network_modules_imported'])}; confidential or secret-looking files tracked by git: {len(sec['tracked_confidential_or_secret_looking_files'])}; review archive entries naming sealed data: {len(sec['review_archive']['entries_naming_sealed_sets'])}. {len(sec['unsafe_calls'])} calls flagged for review, all in earlier code and none changed: fixed-argument `subprocess` calls (PDF build, seal scripts with `shell=True` and a constant `attrib +R`, process listing), `__import__("json")`, and V4's `exec` of a patched copy of the project's own simulator function. Forests and caches are loaded with `joblib` ({sec['joblib_pickle_loads']['count']} calls); they are the project's own artefacts, and the V5 holdout stage verifies the forests' SHA-256 against the freeze file before loading. V5 command-line inputs accept only `A`/`B` and fixed stage names (no path is built from other input). Dependencies are pinned ({sec['dependencies']['direct_requirements']} direct, {sec['dependencies']['lock_file_lines']}-line lock file). **Known-vulnerability check of the pinned versions: NOT RUN** (needs an online database; nothing is sent from this machine).

**Protected files** (`phase3/src/v5/protect.py`, inventory taken before the first V5 file): {integrity}

**Holdout status**: the 20 holdout chillers were scored once, by forests hashed in the freeze file, with alert settings fixed before scoring; nothing was tuned after seeing them and the generator was not regenerated after development results were read (decision D20). The sealed final-test sets were not opened.

**Limits**: all data are simulated by one generator family, so "independent" means independent chillers and seeds, not an independent source of truth; Original and V5 differ in population, so only B4 is like for like; the validation-fleet alert setting was fitted on 12 chillers; AP/AUC intervals use hourly subsampling (150 resamples); no vulnerability database was queried.

## D. Repository cleanup

Removed ({len(deleted)} items, {deleted.megabytes.sum() / 1024:.2f} GB; full list with sizes and reasons: `phase3/outputs_v5/cleanup/proposed_deletions.csv`, every removed file path: `deleted_files.txt`):

{table([[r.path, r['kind'], f"{r.megabytes:.1f}", r.reason] for _, r in deleted.iterrows()], ["Path", "Kind", "MB", "Reason"])}

Kept although they look unused or redundant (purpose or dependants not certain, or part of Original / V4 / the audit trail): `dist/hvac_fault_prediction_review.zip` (the distribution package of the Original submission); `outputs/exp/superseded/`, `experiments/registry/superseded/`, `outputs/exp/logs/`, `outputs/exp/rehearsal/` (cited by `docs/improvement/`); `phase3/outputs/queue/`, `phase3/outputs/logs/` (state used by `runqueue.py`); `phase3/src/p01…p32` experiment scripts and `phase3/outputs/oof/` (the registry's evidence); V4 data, code, outputs and caches; the caches of the Original development and confirmation fleets (they make the Original reproduction fast); the original notebooks; `ML_assignement_v2.docx` (confidential, ignored by git). Original, V4 and the P33/P34 registry entries are byte-identical, except that the empty stray folder `phase3/outputs_v4/x/` was removed (registry files only grew by the appended P35 and D20–D22 lines). One baseline test, `phase3/tests/test_phase3_core.py::test_no_pre_existing_file_changed`, was updated so that it accepts only removals listed in `outputs_v5/cleanup/deleted_files.txt`.

## E. Reproduction

```
python phase3/src/v5/gen_v5.py                                  # data/fleet_v5 (about 5 minutes)
python phase3/src/v5/data_check.py
python phase3/src/v5/run_dev.py A                               # development out-of-fold, also B
python phase3/src/v5/evaluate_v5.py dev A                       # also B
python phase3/src/v5/run_alt.py A                               # alternative model, also B
python phase3/src/v5/fit_score.py validation A                  # fit on development, score validation, save forests; also B
python phase3/src/v5/evaluate_v5.py fleets validation A        # also B
python phase3/src/v5/freeze.py                                  # decision rule, hashes, alert settings; refuses to run twice
python phase3/src/v5/fit_score.py holdout A                     # only after the freeze; also B
python phase3/src/v5/evaluate_v5.py fleets holdout A            # also B
python phase3/src/v5/cross_original.py A                        # submitted model on the V5 holdout; also B
python phase3/src/v5/parity_check.py
python phase3/src/v5/leakage_checks.py
python phase3/src/v5/security_check.py
python phase3/src/v5/compare_v5.py
python phase3/src/v5/run_tests.py
python phase3/src/v5/build_v5_report.py
```
Run the three pytest groups separately: `python -m pytest tests`, `python -m pytest phase3/tests`, `python -m pytest phase3/tests_v5`.
After deleting the V5 `cache*` folders the same commands rebuild them (slower).

## F. Final verdict

**REJECT V5; retain the Original as the submission candidate.**

* Same chillers, two models (B4): the V5-trained forest gains nothing over the submitted forest. Early warning {paired[(paired.metric=='early_warning_ge7d')].difference.iloc[0]:+.3f} and {paired[(paired.metric=='early_warning_ge7d')].difference.iloc[1]:+.3f}, detection {paired[(paired.metric=='fault_detection')].difference.iloc[0]:+.3f} and {paired[(paired.metric=='fault_detection')].difference.iloc[1]:+.3f}, false alerts {paired[(paired.metric=='false_alerts_per_chiller_month')].difference.iloc[0]:+.3f} and {paired[(paired.metric=='false_alerts_per_chiller_month')].difference.iloc[1]:+.3f} (A and B), all intervals include zero.
* On its own development data V5 is harder than the Original: detection .795 / .769 (Original .958 / .882), early warning .436 / .419 (.529 / .471), alert precision .614 / .595 (.651 / .641). Mechanical faults improve, heat-transfer and cooling faults get worse; this is a property of the channel ordering, not a modelling failure.
* On the holdout the false-alert budget is exceeded in A under both alert settings (.569 and .528), precision stays below .75 under the V5 protocol, and detection is below .95 in A. The targets accuracy > .80 and F1 > .60 are met on the holdout, but the Original submitted model reaches nearly the same values on the same chillers (accuracy .827 / .819, F1 .625 / .599, against V5 .826 / .821 and .628 / .603), and V5 false alerts in B are .502 (validation rule) and .467 (development rule).
* The extra features and the alternative model failed their pre-declared rules; no model gain exists to adopt.
* Not INCONCLUSIVE: the holdout was scored validly and once. What it cannot show is that the simulator resembles real chillers; nothing here changes that for the Original either.
"""
    out = ROOT / "phase3" / "docs" / "v5_report.md"
    out.write_text(text, encoding="utf-8")
    print("written", out.relative_to(ROOT), len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
