"""Training / validation / development-side-test metrics for the consolidated performance report. Development-side data ONLY (the loaders refuse
sealed sets). Nothing is selected or tuned: the fold models are refitted with the already selected settings (seed 42) so that training metrics can
be measured, and the frozen models are rescored on the non-sealed fleets. Frozen files, OOF scores and earlier metric files are only read.

   python experiments/diagnostics/performance_report.py A   ->  outputs/exp/perf/{rows,events,checks,sizes}_A.csv

Definitions
  training     fold k: the 15 training chillers that ALL four model kinds were fitted on, rows before cut - 14 d (lifecycle purge applied), 15-min resolution
  validation   fold k: the 6 held-out chillers after the cut
  devtest      frozen models (fitted on all 24 development chillers) on independent non-sealed fleets
  row threshold  F1-optimal on development out-of-fold scores (training/validation of fold k: the other three folds; devtest: all four folds)
  Brier          sigmoid calibration (training/validation: fitted on the other three folds; devtest: the frozen calibrator)
  events         alerts at the operating point chosen on the other three folds (training/validation) or the frozen operating point (devtest)"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import tensorflow, keras  # noqa: F401,E401  loaded first: if the operating system refuses a library, stop before hours of work
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, roc_auc_score, brier_score_loss, precision_recall_curve
import matrix, alert_eval, score_set
from hybrid import basis, KNOTS
from oof_analysis import OOF, split_scores
from evaluation import STEPS_PER_DAY
from phase2 import fleet, feats, models, baselines, alerts, labels, frozen_eval as FE

OUT = ROOT / "outputs/exp/perf"
FOLDS = (0, 1, 2, 3)
HS = (14, 7, 3)
RULES = ("vibration", "vibration_z", "COP", "COP_z", "supply_temp", "supply_temp_z", "output_per_load", "output_per_load_z", "calendar")
FLEETS = ("pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev")
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def f1_threshold(y, s):
    pr, rc, th = precision_recall_curve(y, s)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[int(np.argmax(f1[:-1]))])


def row_block(meta, scores, h, thr, calib=None, prevalence=None, probability=True):
    """Row-level metrics over the scored rows of a list of chillers."""
    ys, ss = [], []
    for m, s in zip(meta, scores):
        ok = m["scored"][h] & ~np.isnan(s); ys.append(m["label"][h][ok]); ss.append(s[ok])
    y, s = np.concatenate(ys).astype(int), np.concatenate(ss).astype("float64")
    p = s >= thr
    tp, fp, fn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    out = {"rows": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()), "ap": float(AP(y, s)), "auc": float(roc_auc_score(y, s)),
           "threshold": thr, "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
    if calib is not None:
        cal = 1 / (1 + np.exp(-(calib[0] * logit(s) + calib[1])))
        out["brier"] = float(brier_score_loss(y, cal)); out["brier_kind"] = "sigmoid calibrated"
    elif probability and s.min() >= 0 and s.max() <= 1:
        out["brier"] = float(brier_score_loss(y, s)); out["brier_kind"] = "raw probability"
    if "brier" in out and prevalence is not None:
        out["brier_constant"] = float(brier_score_loss(y, np.full(len(y), prevalence)))
    return out


def event_block(items_meta, scores, h, op):
    """Alert results of a list of chillers at one operating point (None = no threshold met the budget: no alerts)."""
    tot = np.zeros(len(alerts.STAT)); leads = []
    for m, s in zip(items_meta, scores):
        u = alerts.make_unit(0, m["cid"], s, m["fault"], m["onsets"][h], np.nan_to_num(m["label"][h]), m["scored"][h], h)
        if op is None:
            tot[alerts.STAT.index("faults")] += len(u["onsets"]); tot[alerts.STAT.index("rows")] += u["n"]; tot[alerts.STAT.index("scored_rows")] += u["n_scored"]
            continue
        row, ld, _, _ = alerts.evaluate_unit(u, op["threshold"], op["k"], op["close_h"], op["smoothing"], want_leads=True)
        tot += np.array(row); leads += ld
    g = lambda n: float(tot[alerts.STAT.index(n)])
    months = g("scored_rows") / STEPS_PER_DAY / alerts.DAYS_PER_MONTH
    true = g("detected") + g("duplicate")
    got = [x for x in leads if x is not None]
    return {"events": int(g("faults")), "detected": int(g("detected")), "early_half_h": int(g("early")), "early_7d": int(sum(x >= 7 for x in got)),
            "alerts": int(g("alerts")), "true_alerts": int(true), "false_alerts": int(g("false")), "chiller_months": months,
            "median_lead_days": float(np.median(got)) if got else np.nan}


# ------------------------------------------------------------------------------------------------- development folds
def truncated_items(chillers, fold, cids):
    """The training period of the given chillers as contiguous items (same purge as training)."""
    cut = fold["cut"]; end_time = cut - pd.Timedelta(days=14)
    start = labels.COMMISSIONING_DAYS * STEPS_PER_DAY
    items = fleet._assemble(chillers, [], sorted(cids), fold["params"], lambda ch, d: np.zeros(len(d), bool),
                            lambda ch, d: start, lambda ch, d: np.zeros(len(d), bool))["val"]
    for it in items:
        ch = chillers[it["cid"]]; idx = ch["data"].index
        ok = np.asarray(idx < end_time).copy()
        for e in ch["events"].itertuples():
            if e.onset >= cut: ok &= ~np.asarray((idx >= e.degradation_start) & (idx < cut))
        end = int(np.searchsorted(idx, end_time)); lo = it["start_pos"] - it["offset"]; n = end - lo
        it["X"] = it["X"].iloc[:n]
        for key in ("fault", "times", "is_gap", "seq_ok"): it[key] = it[key][:n]
        for h in fleet.HORIZONS:
            it["label"][h] = it["label"][h][:n]; it["scored"][h] = it["scored"][h][:n] & ok[lo:end]
            it["onsets"][h] = it["onsets"][h][it["onsets"][h] < end - start]
        it["fault_seg"] = it["fault"][it["offset"]:]; it["seg_len"] = n - it["offset"]
    return items


def development(variant, sel, rows, events, checks):
    chillers = fleet.load_set("development", variant, "P0")
    meta = {k: joblib.load(OOF / "development" / variant / "P0" / f"valmeta_fold{k}.joblib") for k in FOLDS}
    jobs = {(kind, h): matrix.jid(kind, sel["lstm_featureset" if kind == "lstm" else "featureset"], cfg, h) for kind, cfg in sel["best"].items() for h in HS}
    jobs[("hybrid_rf_calendar", 14)] = "ens__hyb_rf_cal"

    def oof(job, k):
        z = np.load(OOF / "development" / variant / "P0" / job / f"fold{k}.npz", allow_pickle=True)
        return split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])

    folds, train_items, train_meta, rule_train, rule_val = {}, {}, {}, {}, {}
    for k in FOLDS:
        f = fleet.get_fold("development", variant, "P0", k)
        folds[k] = f
        train_items[k] = truncated_items(chillers, f, sorted(f["train_chillers"])[:-3])
        train_meta[k] = FE.valmeta(train_items[k])
        rule_train[k] = [baselines.rule_scores(chillers[it["cid"]]["data"]) for it in train_items[k]]
        rule_train[k] = {r: [d[r][it["start_pos"]:it["start_pos"] + it["seg_len"]] for d, it in zip(rule_train[k], train_items[k])] for r in RULES}
        rv = [baselines.rule_scores(chillers[it["cid"]]["data"]) for it in f["val"]]
        rule_val[k] = {r: [d[r][it["start_pos"]:] for d, it in zip(rv, f["val"])] for r in RULES}
        print("fold", k, "training items built", flush=True)

    # nested operating points (chosen on the other folds' out-of-fold units), as in dev_criteria.py
    ops = {}
    specs = {(n, h): ("job", j) for (n, h), j in jobs.items()}
    specs.update({(f"rule_{r}", h): ("rule", r) for r in RULES for h in HS})
    for (name, h), spec in specs.items():
        out, _, _ = alert_eval.evaluate("development", variant, "P0", name, spec, h=h)
        for r in out:
            if r["mode"] == "nested_leave_one_fold_out":
                ops[(name, h, r["budget"])] = {c["fold"]: c for c in json.loads(r["chosen"]) if c}
    print("operating points done", flush=True)

    def thresholds_and_calibration(score_of, k, h):
        ys, ss = [], []
        for j in FOLDS:
            if j == k: continue
            for m, s in zip(meta[j], score_of(j)):
                ok = m["scored"][h] & ~np.isnan(s); ys.append(m["label"][h][ok]); ss.append(s[ok])
        y, s = np.concatenate(ys).astype(int), np.concatenate(ss).astype("float64")
        clf = LogisticRegression(C=1e6, max_iter=300).fit(logit(s)[:, None], y) if s.min() >= 0 and s.max() <= 1 else None
        return f1_threshold(y, s), None if clf is None else (float(clf.coef_[0, 0]), float(clf.intercept_[0])), float(y.mean())

    def record(name, h, k, split, m, s, thr, calib, prev, probability=True):
        rows.append({"set": "development", "split": split, "fold": k, "model": name, "h": h,
                     **row_block(m, s, h, thr, calib, prev, probability)})
        for b in (0.5, 1.0):
            events.append({"set": "development", "split": split, "fold": k, "model": name, "h": h, "budget": b,
                           **event_block(m, s, h, ops[(name, h, b)].get(k))})

    rf14 = {}
    for k in FOLDS:
        f = folds[k]; sets = feats.feature_sets(f["dictionary"])
        for kind, cfg in sel["best"].items():
            cols = sets[sel["lstm_featureset" if kind == "lstm" else "featureset"]]
            for h in HS:
                t = time.time()
                model, info = models.fit_model(kind, cfg, f, cols, h=h, seed=42, n_jobs=2)
                val = model.predict_items(f["val"]); train = model.predict_items(train_items[k])
                thr, calib, prev = thresholds_and_calibration(lambda j: oof(jobs[(kind, h)], j), k, h)
                saved = oof(jobs[(kind, h)], k)
                diff = max(float(np.nanmax(np.abs(a - b))) for a, b in zip(val, saved))
                ap_new = row_block(meta[k], val, h, thr)["ap"]; ap_old = row_block(meta[k], saved, h, thr)["ap"]
                checks.append({"check": "refit_vs_saved_validation", "set": "development", "fold": k, "model": kind, "h": h,
                               "ap_saved": ap_old, "ap_recomputed": ap_new, "max_score_difference": diff})
                # the saved out-of-fold scores stay the official validation result; the refit supplies the training scores
                record(kind, h, k, "validation", meta[k], saved, thr, calib, prev)
                record(kind, h, k, "training", train_meta[k], train, thr, calib, prev)
                if kind == "rf" and h == 14: rf14[k] = train
                print(f"fold {k} {kind} h{h} {time.time() - t:.0f}s  AP saved {ap_old:.4f} refit {ap_new:.4f}", flush=True)
        # hybrid: stacking weights from the other folds' out-of-fold rows, applied to this fold's RF training scores
        cal_val = {j: rule_val_calendar(variant, j) for j in FOLDS}
        Xs, ys = [], []
        for j in FOLDS:
            if j == k: continue
            for m, s, c in zip(meta[j], oof(jobs[("rf", 14)], j), cal_val[j]):
                ok = m["scored"][14] & ~np.isnan(s) & ~np.isnan(c); Xs.append(basis(c[ok], logit(s[ok]))); ys.append(m["label"][14][ok])
        clf = LogisticRegression(C=10.0, max_iter=500).fit(np.vstack(Xs), np.concatenate(ys))
        train = []
        for s, c in zip(rf14[k], rule_train[k]["calendar"]):
            o = np.full(len(s), np.nan, dtype="float32"); ok = ~np.isnan(s) & ~np.isnan(c); o[ok] = clf.predict_proba(basis(c[ok], logit(s[ok])))[:, 1]; train.append(o)
        thr, _, prev = thresholds_and_calibration(lambda j: oof("ens__hyb_rf_cal", j), k, 14)
        record("hybrid_rf_calendar", 14, k, "validation", meta[k], oof("ens__hyb_rf_cal", k), thr, None, prev)
        record("hybrid_rf_calendar", 14, k, "training", train_meta[k], train, thr, None, prev)
        for r in RULES:
            for h in HS:
                thr, _, prev = thresholds_and_calibration(lambda j: rule_val[j][r], k, h)
                record(f"rule_{r}", h, k, "validation", meta[k], rule_val[k][r], thr, None, None, probability=False)
                record(f"rule_{r}", h, k, "training", train_meta[k], rule_train[k][r], thr, None, None, probability=False)

    # thresholds for the fleets: F1-optimal on ALL development out-of-fold scores
    def pooled_thr(score_of, h):
        ys, ss = [], []
        for j in FOLDS:
            for m, s in zip(meta[j], score_of(j)):
                ok = m["scored"][h] & ~np.isnan(s); ys.append(m["label"][h][ok]); ss.append(s[ok])
        return f1_threshold(np.concatenate(ys).astype(int), np.concatenate(ss))
    thr_all = {f"{n}_h{h}": pooled_thr(lambda j: oof(job, j), h) for (n, h), job in jobs.items()}
    thr_all.update({f"rule_{r}_h{h}": pooled_thr(lambda j: rule_val[j][r], h) for r in RULES for h in HS})
    return thr_all, chillers, folds, train_items


_CAL = {}
def rule_val_calendar(variant, k):
    from oof_analysis import rule_arrays
    if (variant, k) not in _CAL: _CAL[(variant, k)] = rule_arrays("development", variant, "P0", k)["calendar"]
    return _CAL[(variant, k)]


def original_thresholds():
    v = pd.read_csv(ROOT / "outputs/predictions/validation_scores.csv")
    v = v[v["scored"].astype(bool) & v["label"].notna()]
    out = {}
    for k in ("rf", "xgb", "lstm"):
        ok = v[f"{k}|all"].notna()
        out[f"original_{k}_h14"] = f1_threshold(v.loc[ok, "label"].astype(int), v.loc[ok, f"{k}|all"])
    return out


# ------------------------------------------------------------------------------------------------- independent non-sealed fleets
def fleets(variant, thr_all, rows, events, checks):
    from phase2 import original_eval
    frozen = json.loads((ROOT / f"experiments/registry/frozen_candidates_{variant}.json").read_text())
    pipe = joblib.load(ROOT / "outputs/exp/models" / variant / "pipeline.joblib")
    mods = score_set.load_models(variant, frozen)
    thr_all = {**thr_all, **original_thresholds()}
    for set_name in FLEETS:
        chillers = fleet.load_set(set_name, variant, "P0")
        items = fleet.build_items(chillers, pipe["params"])
        fz = {**frozen, "candidates": frozen["candidates"] + original_eval.original_candidates(set_name, variant, chillers, items)}
        scored, _ = FE.score_all(items, chillers, mods, fz)
        meta = FE.valmeta(items)
        saved = pd.read_csv(ROOT / f"outputs/exp/metrics/frozen_{set_name}_{variant}_summary.csv")
        for name, (c, s) in scored.items():
            h = c["h"]; base = name.rsplit("_h", 1)[0]
            cal = c.get("calibrator"); cal = None if cal is None else (cal["a"], cal["b"])
            r = row_block(meta, s, h, thr_all[name], cal, None if c["kind"] == "rule" else c["prevalence"], probability=c["kind"] != "rule")
            rows.append({"set": set_name, "split": "devtest", "fold": -1, "model": base, "h": h, **r})
            was = saved[(saved.candidate == name) & saved.budget.isna()]
            if len(was): checks.append({"check": "rescore_vs_saved_fleet", "set": set_name, "fold": -1, "model": base, "h": h,
                                        "ap_saved": float(was.ap.iloc[0]), "ap_recomputed": r["ap"]})
            for b, op in c["alert"].items():
                ev = event_block(meta, s, h, op)
                events.append({"set": set_name, "split": "devtest", "fold": -1, "model": base, "h": h, "budget": float(b), **ev})
                was_e = saved[(saved.candidate == name) & (saved.budget == float(b))]
                if len(was_e): checks.append({"check": "events_vs_saved_fleet", "set": set_name, "fold": -1, "model": base, "h": h, "budget": float(b),
                                              "difference": abs(int(was_e.early.iloc[0]) - ev["early_half_h"]) + abs(int(was_e.false_alerts.iloc[0]) - ev["false_alerts"])})
        print("fleet", set_name, "done", flush=True)


# ------------------------------------------------------------------------------------------------- dataset sizes
def size_row(set_name, variant, part, fold, meta, chillers_n, extra=None):
    out = {"set": set_name, "variant": variant, "part": part, "fold": fold, "chillers": chillers_n, "rows": int(sum(len(m["fault"]) for m in meta))}
    for h in HS:
        out[f"scored_h{h}"] = int(sum(m["scored"][h].sum() for m in meta))
        out[f"positive_h{h}"] = int(sum(np.nansum(m["label"][h][m["scored"][h]]) for m in meta))
    out["events_evaluated"] = int(sum(len(m["onsets"][14]) for m in meta))
    return {**out, **(extra or {})}


def sizes(variant, folds, train_items, out):
    meta = {k: joblib.load(OOF / "development" / variant / "P0" / f"valmeta_fold{k}.joblib") for k in FOLDS}
    for k in FOLDS:
        f = folds[k]; tr = f["train"]
        common = sorted(f["train_chillers"])[:-3]
        out.append(size_row("development", variant, "validation", k, meta[k], len(f["held"]), {"cut": str(f["cut"].date()), "chiller_ids": " ".join(f["held"])}))
        hourly = {f"hourly_fit_rows_h{h}": int(tr[f"_y{h}"].notna().sum()) for h in HS}
        hourly.update({f"hourly_fit_rows_15chillers_h{h}": int(tr.loc[tr["_chiller"].isin(common), f"_y{h}"].notna().sum()) for h in HS})
        out.append(size_row("development", variant, "training (15 common chillers)", k, FE.valmeta(train_items[k]), len(common),
                            {"cut": str(f["cut"].date()), "training_chillers_total": len(f["train_chillers"]), **hourly}))


def fleet_sizes(variant, out):
    pipe = joblib.load(ROOT / "outputs/exp/models" / variant / "pipeline.joblib")
    for set_name in ("development",) + FLEETS:
        chillers = fleet.load_set(set_name, variant, "P0")
        meta = []
        off = labels.COMMISSIONING_DAYS * STEPS_PER_DAY
        for c in sorted(chillers):
            ch = chillers[c]
            meta.append({"fault": ch["fault"], "label": {h: ch["labels"][h][0] for h in HS}, "scored": {h: ch["labels"][h][1] for h in HS},
                         "onsets": {h: [o for o in ch["onsets"][h] if o >= off] for h in HS}})
        out.append(size_row(set_name, variant, "whole set", -1, meta, len(chillers), {"events_total": int(sum(len(chillers[c]["events"]) for c in chillers))}))


def main(variant):
    OUT.mkdir(parents=True, exist_ok=True)
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    rows, events, checks, size = [], [], [], []
    dump = lambda: [pd.DataFrame(d).to_csv(OUT / f"{n}_{variant}.csv", index=False) for n, d in (("rows", rows), ("events", events), ("checks", checks), ("sizes", size))]
    thr_all, chillers, folds, train_items = development(variant, sel, rows, events, checks)
    sizes(variant, folds, train_items, size); dump()
    fleet_sizes(variant, size); dump()
    fleets(variant, thr_all, rows, events, checks); dump()
    print("DONE", variant)


if __name__ == "__main__":
    main(sys.argv[1])
