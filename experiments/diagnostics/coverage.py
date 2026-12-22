"""Does the reduced training coverage of XGBoost (early stopping on 3 inner chillers) and LSTM (same, plus a 50 % sequence sample) matter?
Development folds only, 14-day horizon, the selected configurations.  Also checks whether the 50 % sample is representative.
  xgb_registered : as selected (early stopping on the inner chillers)          xgb_all : refit on all fold chillers, same number of trees
  lstm_registered: as selected                lstm_full : 100 % of sequences, same early stopping
  lstm_all       : all fold chillers, 100 % of sequences, fixed epoch count = best epoch of lstm_registered
   python experiments/diagnostics/coverage.py A  ->  outputs/exp/metrics/coverage_<v>.csv, coverage_sample_<v>.csv"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import numpy as np, pandas as pd
from phase2 import fleet, feats, models, metrics

def main(variant):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    rows, sample = [], []
    for k in range(4):
        fold = fleet.get_fold("development", variant, "P0", k)
        sets = feats.feature_sets(fold["dictionary"]); meta = fleet_meta(fold)
        def score(name, f, info, t0):
            y, s, _ = metrics.pooled(meta, f.predict_items(fold["val"]), 14); r = metrics.row_summary(y, s)
            rows.append({"run": name, "fold": k, "ap": r["ap"], "lift": r["lift"], "auc": r["auc"], "train_s": info["train_s"], "n_train": info["n_train"], "wall_s": time.time() - t0})
            print(rows[-1], flush=True)
        # XGBoost
        cols = sets[sel["featureset"]]; cfg = sel["best"]["xgb"]
        t = time.time(); f, info = models.fit_model("xgb", cfg, fold, cols); score("xgb_registered", f, info, t)
        X, y, ch = models._train_xy(fold, cols, 14)
        import xgboost as xgb
        t = time.time()
        m = xgb.XGBClassifier(n_estimators=info["best_iteration"] + 1, learning_rate=cfg["lr"], max_depth=cfg["depth"], min_child_weight=cfg["mcw"], subsample=0.8, colsample_bytree=0.6,
                              reg_lambda=cfg.get("lambda", 5.0), scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1) if cfg["cw"] else 1.0, n_jobs=3, random_state=42).fit(X, y)
        score("xgb_all", models.Fitted("xgb", cols, m), {"train_s": time.time() - t, "n_train": len(y)}, t)
        # LSTM
        lcols = sets[sel["lstm_featureset"]]; lc = sel["best"]["lstm"]
        t = time.time(); f, info = models.fit_model("lstm", lc, fold, lcols); score("lstm_registered", f, info, t)
        best = int(np.argmin(info["val_loss"])) + 1
        t = time.time(); f, info2 = models.fit_model("lstm", {**lc, "frac": 1.0}, fold, lcols); score("lstm_full", f, info2, t)
        t = time.time(); f, info3 = models.fit_model("lstm", {**lc, "frac": 1.0, "all_chillers": True, "epochs": best}, fold, lcols); score("lstm_all", f, info3, t)
        # representativeness of the sample actually drawn (same generator and order as lstm_fit)
        W = lc["window_h"]; tr = fold["train"]; chillers = sorted(fold["train_hourly"]); cid, lab = [], []
        for c in chillers[:-3]:
            hourly, seq_ok = fold["train_hourly"][c]; part = tr[tr["_chiller"] == c]; pos = part["_pos"].to_numpy() // 4; yy = part["_y14"].to_numpy()
            ok = ~np.isnan(yy) & (pos >= W - 1) & seq_ok[pos]; cid += [c] * int(ok.sum()); lab += list(yy[ok])
        cid, lab = np.array(cid), np.array(lab); keep = np.random.default_rng(42).random(len(lab)) < 0.5
        per = pd.Series(keep).groupby(cid).mean()
        sample.append({"fold": k, "sequences": len(lab), "sampled": int(keep.sum()), "positive_share_all": float(lab.mean()), "positive_share_sampled": float(lab[keep].mean()),
                       "min_chiller_fraction": float(per.min()), "max_chiller_fraction": float(per.max())})
        pd.DataFrame(rows).to_csv(ROOT / f"outputs/exp/metrics/coverage_{variant}.csv", index=False)
        pd.DataFrame(sample).to_csv(ROOT / f"outputs/exp/metrics/coverage_sample_{variant}.csv", index=False)

def fleet_meta(fold):
    from phase2 import frozen_eval
    return frozen_eval.valmeta(fold["val"])

if __name__ == "__main__":
    main(sys.argv[1])
