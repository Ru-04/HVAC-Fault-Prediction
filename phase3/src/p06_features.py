"""P06 (own-recent-behaviour normalization), P07 (degradation features) and P07-H (repair history) on the development folds.
   python phase3/src/p06_features.py A   ->  phase3/outputs/p06/{results,decisions,control_check}_A.csv
Same models, settings, seed and folds as Phase 2; only the columns change. The control re-fits the Phase 2 selected set and
must reproduce the saved out-of-fold scores."""
import sys
import numpy as np, pandas as pd
import p3common as C
import p3run
from phase2 import models

SETS = {"control": ("base",), "plus_comm": ("base", "comm"), "plus_recent": ("base", "recent"), "raw_recent": ("raw", "calendar", "recent"),
        "plus_comm_recent": ("base", "comm", "recent"), "plus_degradation": ("base", "degradation"), "plus_recent_degradation": ("base", "recent", "degradation"),
        "plus_history": ("base", "history"), "plus_recent_degradation_history": ("base", "recent", "degradation", "history"), "history_only": ("history", "calendar")}
KINDS = ("rf", "xgb", "lr")
EXPERIMENT = {"plus_comm": "P06", "plus_recent": "P06", "raw_recent": "P06", "plus_comm_recent": "P06", "plus_degradation": "P07", "plus_recent_degradation": "P07",
              "plus_history": "P07-H", "plus_recent_degradation_history": "P07-H", "history_only": "P07-H"}


def job(variant, kind, groups):
    def fn(fold, k):
        g = p3run.feature_groups(fold)
        cols = list(dict.fromkeys(c for name in groups for c in g[name]))
        cfg = C.SELECTION[variant]["best"][kind]
        model, _ = models.fit_model(kind, cfg, fold, cols, h=14, seed=42, n_jobs=2)
        return model.predict_items(fold["val"])
    return fn


def main(variant):
    out = C.out_dir("p06")
    jobs = {f"{s}__{k}": job(variant, k, groups) for s, groups in SETS.items() for k in KINDS}
    p3run.run(variant, jobs)
    checks = []
    for k in KINDS:
        saved, now = C.scores(variant, k), p3run.load(variant, f"control__{k}")
        checks.append({"model": k, "max_score_difference": max(float(np.nanmax(np.abs(a - b))) for a, b in zip(saved, now))})
    pd.DataFrame(checks).to_csv(out / f"control_check_{variant}.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False), flush=True)
    rows = []
    for name in jobs:
        rows += p3run.evaluate(variant, name, p3run.load(variant, name))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
        print("scored", name, flush=True)


def decide():
    """Apply the pre-set rule once both variants exist."""
    out = C.out_dir("p06")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB"])
    rows = []
    for s in SETS:
        if s == "control":
            continue
        for k in KINDS:
            detail, kept = p3run.compare(t, f"control__{k}", f"{s}__{k}")
            for d in detail:
                rows.append({"experiment": EXPERIMENT[s], "features": s, "model": k, **d, "kept": kept})
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    decide() if sys.argv[1] == "decide" else main(sys.argv[1])
