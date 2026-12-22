"""Model-seed robustness: the selected configurations refitted with seeds 43 and 44 (42 is the registered run), 14-day horizon.
Logistic regression is deterministic and is not repeated.
   python experiments/training/run_seeds.py A  ->  outputs/exp/oof_seeds/<v>/<kind>_seed<s>/fold<k>.npz, outputs/exp/metrics/seeds_model_<v>.csv"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import joblib, numpy as np, pandas as pd
import matrix
from phase2 import fleet, feats, models, metrics
from oof_analysis import OOF, split_scores

def main(variant):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    rows = []
    for k in range(4):
        fold = fleet.get_fold("development", variant, "P0", k); sets = feats.feature_sets(fold["dictionary"])
        meta = joblib.load(OOF / "development" / variant / "P0" / f"valmeta_fold{k}.joblib")
        for kind in ("rf", "xgb", "lstm"):
            fs = sel["lstm_featureset" if kind == "lstm" else "featureset"]; job = matrix.jid(kind, fs, sel["best"][kind], 14)
            for seed in (42, 43, 44):
                if seed == 42:
                    z = np.load(OOF / "development" / variant / "P0" / job / f"fold{k}.npz", allow_pickle=True)
                    s = split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])
                else:
                    f = ROOT / "outputs/exp/oof_seeds" / variant / f"{kind}_seed{seed}" / f"fold{k}.npz"
                    if f.exists():
                        z = np.load(f, allow_pickle=True); s = split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])
                    else:
                        s, info = models.fit_predict(kind, sel["best"][kind], fold, sets[fs], h=14, seed=seed, n_jobs=2)
                        f.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(f, scores=np.concatenate(s).astype("float32"), info=json.dumps({"job": job, "seed": seed, "lengths": [len(x) for x in s]}))
                y, v, _ = metrics.pooled(meta, s, 14); r = metrics.row_summary(y, v)
                rows.append({"model": kind, "seed": seed, "fold": k, "ap": r["ap"], "lift": r["lift"]})
                print(kind, seed, k, round(r["lift"], 4), flush=True)
        pd.DataFrame(rows).to_csv(ROOT / f"outputs/exp/metrics/seeds_model_{variant}.csv", index=False)

if __name__ == "__main__":
    main(sys.argv[1])
