"""Seed repeats of shortlisted systems (execution_plan_v2.md). Only the model seed changes; features, folds, settings and the
operating-point rule are identical to the seed-42 run.
   python phase3/src/seeds.py A|B seed[,seed...] source:name [source:name ...]   ->  phase3/outputs/seeds/results_{variant}.csv
Rows are named  <name>@seed<N>.  Controls (Phase 2 settings) come from noise.py for seeds 42-46.
The first call with a control name (e.g. p06:control__xgb) also checks that this machinery reproduces noise.py exactly."""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import p3common as C
import p3run
import seed43

patched = False


def seeded_oof(seed):
    def path(variant, name):
        d = C.out_dir("seeds") / "oof" / f"seed{seed}" / variant / name
        d.mkdir(parents=True, exist_ok=True)
        return d
    return path


def scores(source, variant, name, seed):
    global patched
    seed43.SEED = seed
    if not patched:
        for cls in (RandomForestClassifier, xgb.XGBClassifier):
            seed43.force_seed(cls)
        patched = True
    seed43.seeded_dir = lambda variant, nm: seeded_oof(seed)(variant, nm)
    p3run.oof_path = seeded_oof(seed)
    return seed43.scores_of(source, variant, name)


def main(variant, seeds, items):
    out = C.out_dir("seeds") / f"results_{variant}.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    have = {r["name"] for r in rows}
    for seed in seeds:
        for source, name in items:
            tag = f"{name}@seed{seed}"
            if tag in have:
                continue
            sc = scores(source, variant, name, seed)
            res = p3run.evaluate(variant, tag, sc, probability=not name.startswith("specific"))
            rows += [{**r, "seed": seed, "base_name": name, "source": source} for r in res]
            pd.DataFrame(rows).to_csv(out, index=False)
            print(variant, tag, "done", flush=True)
            if name.startswith("control__"):
                ref = pd.read_csv(C.OUT / "noise" / f"results_{variant}.csv")
                kind = name.split("__")[1]
                a = ref[(ref.model == kind) & (ref.seed == seed) & (ref.budget == .5)].ap.iloc[0]
                b = [r for r in res if r["budget"] == .5][0]["ap"]
                print("  reproduces noise.py:", abs(a - b) < 1e-9, f"({a:.6f} vs {b:.6f})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2].split(",")], [tuple(a.split(":", 1)) for a in sys.argv[3:]])
