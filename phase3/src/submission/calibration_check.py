"""How far is the forest's score from a probability? Read-only check of the saved predictions of the frozen candidate.

    python phase3/src/submission/calibration_check.py   ->  phase3/outputs_submission/calibration.json

The assignment asks for a failure probability (%) per time step. The score of a Random Forest is a vote share, not a calibrated probability, so this file measures
it (Brier score against the constant guess "always the base rate", and the share of rows whose mean score is close to the observed rate in ten score bins).
Development out-of-fold scores and the seven confirmation fleets are used; no sealed data. Nothing is recalibrated: the frozen candidate is not changed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PRED = ROOT / "phase3" / "outputs" / "predictions"
OUT = ROOT / "phase3" / "outputs_submission" / "calibration.json"
SETS = ("pilot", "rep1", "rep2", "rep3", "stress", "memoryless", "irregular_dev")


def summarise(y, s):
    base = y.mean()
    bins = np.minimum((s * 10).astype(int), 9)
    table = [{"score_bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "rows": int((bins == b).sum()), "mean_score": float(s[bins == b].mean()), "observed_rate": float(y[bins == b].mean())}
             for b in range(10) if (bins == b).any()]
    return {"rows": int(len(y)), "base_rate": float(base), "brier_score": float(np.mean((s - y) ** 2)), "brier_constant_base_rate": float(np.mean((base - y) ** 2)),
            "mean_score": float(s.mean()), "bins": table}


def main():
    result = {}
    for v in "AB":
        dev = pd.read_csv(PRED / f"predictions_dev_oof_{v}.csv.gz")
        cols = dev.columns.tolist()
        final = next(c for c in cols if "final" in c.lower() and "score" in c.lower()) if any("final" in c.lower() and "score" in c.lower() for c in cols) else None
        conf = pd.concat([pd.read_csv(PRED / f"predictions_{v}_{s}.csv.gz") for s in SETS])
        conf = conf[(conf.scored == 1) & conf.score.notna()]
        result[v] = {"confirmation_fleets": summarise(conf.label_14d.to_numpy(float), conf.score.to_numpy(float)), "development_columns": cols}
        if final:
            d = dev[(dev.scored == 1) & dev[final].notna()]
            result[v]["development_out_of_fold"] = summarise(d.label_14d.to_numpy(float), d[final].to_numpy(float))
            result[v]["development_score_column"] = final
    OUT.write_text(json.dumps(result, indent=1))
    for v, r in result.items():
        for k in ("development_out_of_fold", "confirmation_fleets"):
            if k in r:
                print(v, k, {a: round(b, 4) for a, b in r[k].items() if a in ("rows", "base_rate", "brier_score", "brier_constant_base_rate", "mean_score")})


if __name__ == "__main__":
    main()
