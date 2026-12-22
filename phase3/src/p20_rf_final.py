"""P20: the final Random Forest round. Frozen Phase 2 hyperparameters, seed 42, same folds and alert protocol as every other experiment.
   python phase3/src/p20_rf_final.py A|B [job names...]   ->  phase3/outputs/p20/results_{v}.csv   (dev OOF: outputs/oof/{v}/<name>__rf)
Reused (not re-run): control__rf, plus_degradation__rf.  New: plus_long, degradation_long, and the ablation sets."""
import sys
import numpy as np, pandas as pd
import p3common as C
import p3run
from phase2 import models

SETS = {"plus_long": ("base", "long"),
        "plus_longsel": ("base", "long_sel"),                      # P20b: only the 22 long-window columns the pattern analysis supports
        "degradation_longsel": ("base", "degradation", "long_sel"),
        "degradation_long": ("base", "degradation", "long"),
        # one ablation round: remove one family of long features from the candidate
        "abl_no_level": ("base", "degradation", "long_variab", "long_trend", "long_agree"),
        "abl_no_variability": ("base", "degradation", "long_level", "long_trend", "long_agree"),
        "abl_no_trend": ("base", "degradation", "long_level", "long_variab", "long_agree"),
        "abl_no_dt": ("base", "degradation", "long_level", "long_variab", "long_trend", "long_agree")}
REUSED = ("control__rf", "plus_degradation__rf")


def job(variant, groups, dropped=None):
    def fn(fold, k):
        g = p3run.feature_groups(fold)
        cols = list(dict.fromkeys(c for name in groups for c in g[name]))
        if dropped:
            cols = [c for c in cols if c not in set(g[dropped])]
        model, _ = models.fit_model("rf", C.SELECTION[variant]["best"]["rf"], fold, cols, h=14, seed=42, n_jobs=2)
        return model.predict_items(fold["val"])
    return fn


def jobs_for(variant):
    out = {f"{n}__rf": job(variant, g) for n, g in SETS.items() if n != "abl_no_dt"}
    out["abl_no_dt__rf"] = job(variant, ("base", "degradation", "long"), dropped="long_dt")
    return out


def main(variant, names):
    out = C.out_dir("p20")
    jobs = jobs_for(variant)
    jobs = {n: f for n, f in jobs.items() if not names or n in names or n.replace("__rf", "") in names}
    p3run.run(variant, jobs)
    rows = []
    for name in list(REUSED) + list(jobs):
        rows += p3run.evaluate(variant, name, p3run.load(variant, name))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
        print("scored", name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
