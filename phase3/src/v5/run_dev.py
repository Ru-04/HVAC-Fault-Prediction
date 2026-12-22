"""V5 development stage: out-of-fold scores of the frozen Random Forest on the 24 V5 development chillers (4 chiller-group folds, 14-day purge).

    python phase3/src/v5/run_dev.py A|B        ->  phase3/outputs_v5/oof/<variant>/<system>__rf  and  dev_results_<variant>.csv

Systems: control (53 base features, the original forest), plus_degradation (+ 39 d_ features, the submitted model), plus_v5 (+ 6 v_ features).
Hyperparameters are the frozen Phase 2 values; nothing is tuned here.
"""
import sys

import v5env
from v5env import C, fleet, p3run
import joblib
import pandas as pd

import p20_rf_final as P20
from phase2 import frozen_eval as FE

SYSTEMS = {"control__rf": ("base",), "plus_degradation__rf": ("base", "degradation"), "plus_v5__rf": ("base", "degradation", "v5")}


def main(variant):
    # valmeta (what Phase 2 saved for the original benchmark), rebuilt from the V5 folds
    folder = C.OOF / "development" / variant / "P0"
    folder.mkdir(parents=True, exist_ok=True)
    for k in C.FOLDS:
        if not (folder / f"valmeta_fold{k}.joblib").exists():
            joblib.dump(FE.valmeta(fleet.get_fold("development", variant, "P0", k)["val"]), folder / f"valmeta_fold{k}.joblib")
    jobs = {name: P20.job(variant, groups) for name, groups in SYSTEMS.items()}
    p3run.run(variant, jobs)
    rows = []
    for name in jobs:
        rows += p3run.evaluate(variant, name, p3run.load(variant, name))
    pd.DataFrame(rows).to_csv(C.OUT / f"dev_results_{variant}.csv", index=False)
    print(variant, "development stage done", flush=True)


if __name__ == "__main__":
    main(v5env.variant_arg(sys.argv[1]))
