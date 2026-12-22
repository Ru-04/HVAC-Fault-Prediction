"""Noise floor: the control models refitted with model seeds 42-46 (nothing else changes). Any change smaller than the spread
seen here cannot be told apart from run-to-run variation.
   python phase3/src/noise.py A  ->  phase3/outputs/noise/results_A.csv"""
import sys
import pandas as pd
import p3common as C
import p3run
from phase2 import models

SEEDS = (42, 43, 44, 45, 46)
KINDS = ("rf", "xgb")


def job(variant, kind, seed):
    def fn(fold, k):
        cols = p3run.feature_groups(fold)["base"]
        model, _ = models.fit_model(kind, C.SELECTION[variant]["best"][kind], fold, cols, h=14, seed=seed, n_jobs=2)
        return model.predict_items(fold["val"])
    return fn


def main(variant):
    out = C.out_dir("noise")
    jobs = {f"seed{s}__{k}": job(variant, k, s) for s in SEEDS for k in KINDS}
    p3run.run(variant, jobs)
    rows = []
    for name in jobs:
        seed, kind = name.split("__")
        rows += [{**r, "model": kind, "seed": int(seed[4:])} for r in p3run.evaluate(variant, name, p3run.load(variant, name))]
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
    d = pd.DataFrame(rows)
    print(d[d.budget == .5].groupby("model")[["ap", "early7_share", "detected_share", "alert_precision"]].agg(["mean", "std", "min", "max"]).round(3).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
