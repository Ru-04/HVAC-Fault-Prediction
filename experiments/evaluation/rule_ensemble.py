"""Planned "ML + best sensor rule" ensemble (plan.md section 7), nested: for fold k the rule's sigmoid scaling and the mixing weight
(grid 0, .25, .5, .75, 1) are fitted on the OTHER folds' out-of-fold rows only.  Retained only per H7: AP gain >= 0.02 in >= 3 of 4 folds.
The sensor rule is the one with the highest development AP (vibration). 14-day horizon.
   python experiments/evaluation/rule_ensemble.py A  ->  outputs/exp/metrics/rule_ensemble_<v>.csv"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
import matrix
from oof_analysis import rule_arrays
from calib_ens import flat, oof, FOLDS

W = (0.0, 0.25, 0.5, 0.75, 1.0)
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

def main(variant):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    perfold = pd.read_csv(ROOT / f"outputs/exp/metrics/horizon_perfold_{variant}.csv")
    g = perfold[(perfold.kind == "rule") & (perfold.h == 14)].groupby("name").ap.mean().sort_values(ascending=False)
    rule = [n for n in g.index if n != "calendar"][0]
    rows = []
    for kind, cfg in sel["best"].items():
        job = matrix.jid(kind, sel["lstm_featureset"] if kind == "lstm" else sel["featureset"], cfg, 14)
        data = {}
        for k in FOLDS:
            y, m, _ = flat(variant, "P0", k, 14); s = oof(variant, "P0", job, k); r = np.concatenate(rule_arrays("development", variant, "P0", k)[rule])
            ok = m & ~np.isnan(s) & ~np.isnan(r); data[k] = (y[ok], s[ok].astype(float), r[ok].astype(float))
        for k in FOLDS:
            y_tr, s_tr, r_tr = (np.concatenate([data[j][i] for j in FOLDS if j != k]) for i in range(3))
            sr = LogisticRegression(C=1e6, max_iter=500).fit(r_tr[:, None], y_tr); sm = LogisticRegression(C=1e6, max_iter=500).fit(logit(s_tr)[:, None], y_tr)
            p = lambda s, r: (sm.predict_proba(logit(s)[:, None])[:, 1], sr.predict_proba(r[:, None])[:, 1])
            a, b = p(s_tr, r_tr)
            w = max(W, key=lambda w: AP(y_tr, w * a + (1 - w) * b))
            y, s, r = data[k]; a, b = p(s, r)
            rows.append({"model": kind, "rule": rule, "fold": k, "ml_weight": w, "ap_model": AP(y, s), "ap_ensemble": AP(y, w * a + (1 - w) * b), "ap_rule": AP(y, r)})
    d = pd.DataFrame(rows); d["gain"] = d.ap_ensemble - d.ap_model
    d.to_csv(ROOT / f"outputs/exp/metrics/rule_ensemble_{variant}.csv", index=False)
    s = d.groupby("model").agg(ap_model=("ap_model", "mean"), ap_ensemble=("ap_ensemble", "mean"), gain=("gain", "mean"), folds_gain_02=("gain", lambda x: int((x >= 0.02).sum())), weight=("ml_weight", "mean"))
    print(rule); print(s.round(4).to_string())

if __name__ == "__main__":
    main(sys.argv[1])
