"""Nested calibration (sigmoid / isotonic) and ensemble experiments on protocol-P out-of-fold scores.
Everything for fold k is fitted on the OTHER folds' OOF rows (so no row is calibrated or weighted by its own labels).
   python experiments/evaluation/calib_ens.py calib A P0 <job_id>
   python experiments/evaluation/calib_ens.py ens   A P0 name=jobA+jobB[+jobC] ...   (writes OOF dirs ens__name)"""
import itertools, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments/evaluation"))
import joblib, numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
from phase2 import metrics
from oof_analysis import OOF, rule_arrays

MET = ROOT / "outputs/exp/metrics"; FOLDS = (0, 1, 2, 3)

def flat(variant, method, k, h=14, set_name="development"):
    meta = joblib.load(OOF / set_name / variant / method / f"valmeta_fold{k}.joblib")
    return (np.concatenate([np.nan_to_num(m["label"][h]) for m in meta]), np.concatenate([m["scored"][h] for m in meta]), [len(m["fault"]) for m in meta])

def oof(variant, method, job, k, set_name="development"):
    z = np.load(OOF / set_name / variant / method / job / f"fold{k}.npz", allow_pickle=True); return z["scores"]

def calibration(variant, method, job, h=14):
    rows, bins = [], []
    for k in FOLDS:
        tr = [j for j in FOLDS if j != k]
        Xs, ys = [], []
        for j in tr:
            y, m, _ = flat(variant, method, j, h); s = oof(variant, method, job, j); ok = m & ~np.isnan(s); Xs.append(s[ok]); ys.append(y[ok])
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys); prev = float(ytr.mean())
        y, m, _ = flat(variant, method, k, h); s = oof(variant, method, job, k); ok = m & ~np.isnan(s); yt, st = y[ok], s[ok]
        logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        sig = LogisticRegression(C=1e6, max_iter=300).fit(logit(Xtr)[:, None], ytr); iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(Xtr, ytr)
        for name, p in [("raw", st), ("sigmoid", sig.predict_proba(logit(st)[:, None])[:, 1]), ("isotonic", iso.predict(st))]:
            c = metrics.calibration(yt, p, prev); rows.append({"job": job, "fold": k, "method": name, **c, "ap": AP(yt, p)})
        pb = np.clip((iso.predict(st) * 10).astype(int), 0, 9)
        for b in range(10):
            mm = pb == b
            if mm.any(): bins.append({"job": job, "fold": k, "bin": b, "mean_pred": float(iso.predict(st)[mm].mean()), "observed": float(yt[mm].mean()), "n": int(mm.sum())})
    df = pd.DataFrame(rows); g = df.groupby("method")[["brier", "brier_constant", "ece", "ap"]].mean()
    return df, pd.DataFrame(bins), g

def ensemble(variant, method, name, jobs, h=14):
    """Nested weights on a simplex grid (step .25) maximising pooled AP of the other folds; write OOF dir ens__name."""
    outdir = OOF / "development" / variant / method / f"ens__{name}"; outdir.mkdir(exist_ok=True)
    grid = [w for w in itertools.product(np.arange(0, 1.01, 0.25), repeat=len(jobs)) if abs(sum(w) - 1) < 1e-9]
    S = {k: [oof(variant, method, j, k) for j in jobs] for k in FOLDS}; chosen = {}
    for k in FOLDS:
        tr = [j for j in FOLDS if j != k]
        data = []
        for j in tr:
            y, m, _ = flat(variant, method, j, h); ok = m & ~np.any([np.isnan(s) for s in S[j]], axis=0); data.append((y[ok], np.vstack([s[ok] for s in S[j]]).T))
        y = np.concatenate([d[0] for d in data]); Xs = np.vstack([d[1] for d in data])
        best = max(grid, key=lambda w: AP(y, Xs @ np.array(w))); chosen[k] = [float(x) for x in best]
        s = np.sum([w * x for w, x in zip(best, S[k])], axis=0).astype("float32")
        _, _, lens = flat(variant, method, k, h)
        np.savez_compressed(outdir / f"fold{k}.npz", scores=s, info=json.dumps({"job": {"id": f"ens__{name}", "kind": "ens", "fs": "-", "cfg": {"members": jobs, "weights_nested": chosen[k]}, "h": h}, "lengths": lens,
                                                                               "n_features": 0, "train_s": 0, "predict_s": 0, "wall_s": 0}))
    # deployable weights: fitted on all folds
    data = []
    for j in FOLDS:
        y, m, _ = flat(variant, method, j, h); ok = m & ~np.any([np.isnan(s) for s in S[j]], axis=0); data.append((y[ok], np.vstack([s[ok] for s in S[j]]).T))
    y = np.concatenate([d[0] for d in data]); Xs = np.vstack([d[1] for d in data])
    allw = max(grid, key=lambda w: AP(y, Xs @ np.array(w)))
    return chosen, [float(x) for x in allw]

if __name__ == "__main__":
    cmd, variant, method = sys.argv[1:4]
    if cmd == "calib":
        for job in sys.argv[4:]:
            df, bins, g = calibration(variant, method, job); print(job); print(g.round(4).to_string())
            df.to_csv(MET / f"calib_{variant}_{job[:40].replace('|','_')}.csv", index=False); bins.to_csv(MET / f"calib_bins_{variant}_{job[:40]}.csv", index=False)
    else:
        res = {}
        for spec in sys.argv[4:]:
            name, jobs = spec.split("="); chosen, allw = ensemble(variant, method, name, jobs.split("+")); res[name] = {"jobs": jobs.split("+"), "nested_weights": chosen, "deploy_weights": allw}; print(name, allw)
        (ROOT / "experiments/registry" / f"ensembles_{variant}_{method}.json").write_text(json.dumps(res, indent=1))
