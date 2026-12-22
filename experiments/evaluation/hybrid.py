"""ML + schedule-information hybrid (diagnostic, NOT a pure sensor model).
Nested stacking: for fold k a logistic regression on [logit(ML score), hinge basis of days-since-last-fault] is fitted on the OTHER folds'
out-of-fold rows and applied to fold k.  Writes OOF dir `ens__<name>` so alert/horizon tools can evaluate it like any model.
   python experiments/evaluation/hybrid.py A P0 name=<job_id> [h]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/evaluation"))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
from oof_analysis import OOF, rule_arrays
from calib_ens import flat, oof, FOLDS

KNOTS = (10, 20, 30, 40, 55)
def basis(days, logit):
    d = np.nan_to_num(days, nan=0.0)
    return np.column_stack([logit] + [np.maximum(d - t, 0) / 10.0 for t in KNOTS] + [d / 10.0])

def run(variant, method, name, job, h=14):
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    cal = {k: np.concatenate(rule_arrays("development", variant, method, k)["calendar"]) for k in FOLDS}
    S = {k: oof(variant, method, job, k) for k in FOLDS}
    outdir = OOF / "development" / variant / method / f"ens__{name}"; outdir.mkdir(exist_ok=True)
    for k in FOLDS:
        Xs, ys = [], []
        for j in FOLDS:
            if j == k: continue
            y, m, _ = flat(variant, method, j, h); ok = m & ~np.isnan(S[j]) & ~np.isnan(cal[j]); Xs.append(basis(cal[j][ok], lg(S[j][ok]))); ys.append(y[ok])
        clf = LogisticRegression(C=10.0, max_iter=500).fit(np.vstack(Xs), np.concatenate(ys))
        s = np.full(len(S[k]), np.nan, dtype="float32"); ok = ~np.isnan(S[k]) & ~np.isnan(cal[k])
        s[ok] = clf.predict_proba(basis(cal[k][ok], lg(S[k][ok])))[:, 1]
        _, _, lens = flat(variant, method, k, h)
        np.savez_compressed(outdir / f"fold{k}.npz", scores=s, info=json.dumps({"job": {"id": f"ens__{name}", "kind": "ens", "fs": "-", "cfg": {"member": job, "calendar_basis": KNOTS}, "h": h},
                                                                               "lengths": lens, "n_features": 0, "train_s": 0, "predict_s": 0, "wall_s": 0}))
        y, m, _ = flat(variant, method, k, h); okk = m & ~np.isnan(s)
        print(name, "fold", k, "AP", round(AP(y[okk], s[okk]), 4), "member AP", round(AP(y[okk], S[k][okk]), 4), flush=True)

if __name__ == "__main__":
    variant, method = sys.argv[1:3]
    for spec in sys.argv[3:]:
        name, job = spec.split("="); run(variant, method, name, job)
