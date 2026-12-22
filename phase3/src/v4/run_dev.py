"""EXPERIMENTAL v4 data: the frozen Random Forest (control = base features, final = base + 39 degradation features) on the 24 v4 development chillers,
4 chiller-group folds, same protocol and evaluation code as the original benchmark.   python phase3/src/v4/run_dev.py A|B
->  phase3/outputs_v4/oof/{v}/<name>   and   phase3/outputs_v4/dev_results_{v}.csv"""
import sys
import env
from env import C, p3run, fleet
import joblib, pandas as pd
import p20_rf_final as P20
from phase2 import frozen_eval as FE


def main(v):
    # valmeta (what Phase 2 saved for the original benchmark), rebuilt from the v4 folds
    d = C.OOF / "development" / v / "P0"; d.mkdir(parents=True, exist_ok=True)
    jobs = {"control__rf": P20.job(v, ("base",)), "plus_degradation__rf": P20.job(v, ("base", "degradation"))}
    for k in C.FOLDS:
        if not (d / f"valmeta_fold{k}.joblib").exists():
            fold = fleet.get_fold("development", v, "P0", k)
            joblib.dump(FE.valmeta(fold["val"]), d / f"valmeta_fold{k}.joblib")
    p3run.run(v, jobs)
    rows = []
    for name in jobs:
        rows += p3run.evaluate(v, name, p3run.load(v, name))
    pd.DataFrame(rows).to_csv(C.OUT / f"dev_results_{v}.csv", index=False)
    print(v, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
