"""The one alternative model of the V5 comparison: gradient-boosted trees (XGBoost) with the frozen Phase 2 settings, on the submitted feature set
(53 base + 39 degradation features), development out-of-fold only.

Why this model: V5 lowers fault detection for heat-transfer and cooling faults, where the early signal sits in feature interactions (efficiency, capacity and
temperature moving together); boosted trees can use those interactions where a depth-limited forest averages them away. It enters validation and holdout only if
it beats the forest on development out-of-fold results in both variants (average precision +.01, early warning and detection not lower by more than .01).

    python phase3/src/v5/run_alt.py A|B     ->  phase3/outputs_v5/oof/<variant>/plus_degradation__xgb  and  metrics/{window,alert,events}_dev_xgb_<variant>.csv
"""
import sys

import v5env
from v5env import C, V5_DATA, V5_OUT
import pandas as pd

import evaluate_core as EC
import p3run
from phase2 import models

NAME = "plus_degradation__xgb"
LABEL = {NAME: "alternative (XGBoost, 53 + 39 features)"}


def job(variant):
    def fit(fold, k):
        groups = p3run.feature_groups(fold)
        cols = list(dict.fromkeys(c for g in ("base", "degradation") for c in groups[g]))
        model, _ = models.fit_model("xgb", C.SELECTION[variant]["best"]["xgb"], fold, cols, h=14, seed=42, n_jobs=4)
        return model.predict_items(fold["val"])
    return fit


def main(variant):
    p3run.run(variant, {NAME: job(variant)})
    win, alr, evs = EC.dev_nested(variant, V5_DATA / "development" / f"variant_{variant}", LABEL)
    for name, rows in (("window", win), ("alert", alr), ("events", evs)):
        pd.DataFrame(rows).assign(variant=variant).to_csv(V5_OUT / "metrics" / f"{name}_dev_xgb_{variant}.csv", index=False)
    print(variant, "alternative model evaluated", flush=True)


if __name__ == "__main__":
    main(v5env.variant_arg(sys.argv[1]))
