"""Does computing the chiller bootstrap on every 4th row (instead of every row) change the interval?  Development, variant A, 14 days.
   python experiments/diagnostics/bootstrap_stride.py  ->  outputs/exp/metrics/bootstrap_stride.csv"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import joblib, numpy as np, pandas as pd
import matrix
from oof_analysis import OOF, rule_arrays, split_scores
from phase2 import frozen_eval as FE

sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())["A"]
meta, sc = [], {"rf": [], "calendar": [], "vibration": []}
job = matrix.jid("rf", sel["featureset"], sel["best"]["rf"], 14)
for k in range(4):
    meta += joblib.load(OOF / "development/A/P0" / f"valmeta_fold{k}.joblib")
    z = np.load(OOF / "development/A/P0" / job / f"fold{k}.npz", allow_pickle=True); sc["rf"] += split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])
    for r in ("calendar", "vibration"): sc[r] += rule_arrays("development", "A", "P0", k)[r]
scored = {k: (None, v) for k, v in sc.items()}
rows = []
for ref in ("vibration", "calendar"):
    for stride in (4, 1):
        t = time.time(); r = FE.paired_bootstrap(meta, scored, "rf", ref, 14, n=10000, stride=stride)
        rows.append({"reference": ref, "stride": stride, "diff_point": r["diff_point"], "diff_p5": r["diff_p5"], "diff_p95": r["diff_p95"], "draws": r["draws"], "seconds": round(time.time() - t, 1)})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "outputs/exp/metrics/bootstrap_stride.csv", index=False)
