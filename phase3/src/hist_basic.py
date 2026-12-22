"""Does repair history add information without relying on how regular the maintenance schedule is?  (brief section 17, owner instruction 2026-12-22)
   python phase3/src/hist_basic.py A|B  ->  phase3/outputs/hist/results_{A,B}.csv
history_basic keeps only days since the last repair, repairs so far and the length of the last fault. The two features that
describe the typical interval between faults (and the ratio to it) are left out, because they are what a regular schedule makes easy.
Random forest, Phase 2 settings, seed 42, same folds and protocol as P06/P07."""
import sys
import pandas as pd
import p3common as C
import p3run
from phase2 import models

SETS = {"plus_history_basic": ("base", "history_basic"), "degradation_history_basic": ("base", "degradation", "history_basic")}


def job(variant, groups):
    def fn(fold, k):
        g = p3run.feature_groups(fold)
        cols = list(dict.fromkeys(c for n in groups for c in g[n]))
        return models.fit_model("rf", C.SELECTION[variant]["best"]["rf"], fold, cols, h=14, seed=42, n_jobs=2)[0].predict_items(fold["val"])
    return fn


def main(variant):
    out = C.out_dir("hist")
    jobs = {f"{n}__rf": job(variant, g) for n, g in SETS.items()}
    p3run.run(variant, jobs)
    rows = []
    for n in ("control__rf",):
        rows += p3run.evaluate(variant, n, C.scores(variant, "rf"))
    for n in jobs:
        rows += p3run.evaluate(variant, n, p3run.load(variant, n))
    pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
    print(pd.DataFrame(rows).query("budget==.5")[["name", "ap", "early7_share", "alert_precision", "time_in_alert"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
