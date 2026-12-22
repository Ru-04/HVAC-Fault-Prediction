"""Derive FROZEN operating points / calibrators / hybrid coefficients for one variant from DEVELOPMENT out-of-fold scores only.
   python experiments/registry/freeze_points.py A [P0]  ->  experiments/registry/frozen_candidates_<variant>.json
No sealed or final-test data is read here."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matrix, alert_eval
from oof_analysis import OOF, rule_arrays
from calib_ens import flat, oof, FOLDS
from hybrid import basis, KNOTS

RULES = ["vibration", "vibration_z", "COP", "COP_z", "supply_temp", "supply_temp_z", "output_per_load", "output_per_load_z", "calendar"]
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

def op_from(rows, budget):
    r = [x for x in rows if x["mode"] == "pooled_in_sample" and x["budget"] == budget and x.get("smoothing") is not None][0]
    return {"smoothing": r["smoothing"], "threshold": float(r["threshold"]), "k": int(r["k"]), "close_h": int(r["close_h"]),
            "dev_early_share": r.get("early_share"), "dev_fa_per_chiller_month": r.get("fa_per_chiller_month")}

def pooled_oof(variant, method, job, h):
    ys, ss = [], []
    for k in FOLDS:
        y, m, _ = flat(variant, method, k, h); s = oof(variant, method, job, k); ok = m & ~np.isnan(s); ys.append(y[ok]); ss.append(s[ok])
    return np.concatenate(ys), np.concatenate(ss)

def main(variant, method="P0"):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    cands = []
    for kind, cfg in sel["best"].items():
        fs = sel["lstm_featureset"] if kind == "lstm" else sel["featureset"]
        for h in (14, 7, 3):
            job = matrix.jid(kind, fs, cfg, h)
            rows, _, _ = alert_eval.evaluate("development", variant, method, f"{kind}_h{h}", ("job", job), h=h)
            y, s = pooled_oof(variant, method, job, h)
            clf = LogisticRegression(C=1e6, max_iter=300).fit(logit(s)[:, None], y)
            cands.append({"name": f"{kind}_h{h}", "kind": "model", "model": kind, "h": h, "oof_job": job, "prevalence": float(y.mean()),
                          "calibrator": {"a": float(clf.coef_[0, 0]), "b": float(clf.intercept_[0])}, "alert": {str(b): op_from(rows, b) for b in (0.5, 1.0)}})
            print(cands[-1]["name"], cands[-1]["alert"]["0.5"], flush=True)
    for rule in RULES:
        for h in (14, 7, 3):
            rows, _, _ = alert_eval.evaluate("development", variant, method, f"rule_{rule}_h{h}", ("rule", rule), h=h)
            y = np.concatenate([flat(variant, method, k, h)[0][flat(variant, method, k, h)[1]] for k in FOLDS])
            cands.append({"name": f"rule_{rule}_h{h}", "kind": "rule", "rule": rule, "h": h, "prevalence": float(y.mean()), "calibrator": None,
                          "alert": {str(b): op_from(rows, b) for b in (0.5, 1.0)}})
            print(cands[-1]["name"], cands[-1]["alert"]["0.5"], flush=True)
    # hybrid RF + days-since-last-fault (h14), nested OOF dir written by hybrid.py (ens__hyb_rf_cal) for the operating point
    rf_job = matrix.jid("rf", sel["featureset"], sel["best"]["rf"], 14)
    cal = {k: np.concatenate(rule_arrays("development", variant, method, k)["calendar"]) for k in FOLDS}
    Xs, ys = [], []
    for k in FOLDS:
        y, m, _ = flat(variant, method, k, 14); s = oof(variant, method, rf_job, k); ok = m & ~np.isnan(s) & ~np.isnan(cal[k]); Xs.append(basis(cal[k][ok], logit(s[ok]))); ys.append(y[ok])
    clf = LogisticRegression(C=10.0, max_iter=500).fit(np.vstack(Xs), np.concatenate(ys))
    rows, _, _ = alert_eval.evaluate("development", variant, method, "hybrid_rf_calendar_h14", ("job", "ens__hyb_rf_cal"), h=14)
    cands.append({"name": "hybrid_rf_calendar_h14", "kind": "hybrid", "model": "rf", "h": 14, "prevalence": float(np.concatenate(ys).mean()), "calibrator": None,
                  "hybrid": {"coef": [float(x) for x in clf.coef_[0]], "intercept": float(clf.intercept_[0]), "knots": list(KNOTS)},
                  "alert": {str(b): op_from(rows, b) for b in (0.5, 1.0)}})
    out = {"variant": variant, "method": method, "selection": sel, "candidates": cands, "note": "derived from development out-of-fold scores only"}
    (ROOT / f"experiments/registry/frozen_candidates_{variant}.json").write_text(json.dumps(out, indent=1))
    print("wrote", len(cands), "candidates")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "P0")
