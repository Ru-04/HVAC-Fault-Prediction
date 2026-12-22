"""The seed repeat that rules_v2.md requires before an RF or XGBoost change can be accepted by the operational route.
Candidates marked 'needs seed 43' in phase3/outputs/verdicts.csv are refitted with model seed 43 and compared with the control
refitted with seed 43 (noise.py). Nothing else changes; the seed-42 scores are not touched.
   python phase3/src/seed43.py   ->  phase3/outputs/seed43/results_{A,B}.csv"""
import importlib
import joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import p3common as C
import p3run

SEED = 43


def force_seed(cls):
    original = cls.fit

    def fit(self, *a, **k):
        self.random_state = SEED
        return original(self, *a, **k)
    cls.fit = fit


def seeded_dir(variant, name):
    d = C.out_dir("seed43") / "oof" / variant / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def folds_loop(variant, name, fn):
    """For jobs that take a plain Phase 2 fold."""
    for k in C.FOLDS:
        p = seeded_dir(variant, name) / f"fold{k}.joblib"
        if not p.exists():
            joblib.dump(fn(C.fleet.get_fold("development", variant, "P0", k), k), p, compress=3)


def scores_of(source, variant, name):
    change, kind = name.split("__")
    if source == "p06":
        import p06_features as P
        p3run.run(variant, {name: P.job(variant, kind, P.SETS[change])})
    elif source == "p06b":
        import p06b_norm as P
        folds_loop(variant, name, P.job(variant, kind, P.extras(variant, change)))
    elif source == "p12":
        import p08_p12 as P
        chillers = C.fleet.load_set("development", variant, "P0")
        events = {c: chillers[c]["events"] for c in chillers}
        if change.startswith("specific"):
            p3run.run(variant, {f"specific__{kind}": P.specific_job(variant, kind, events)})
            return P.combine(variant, kind, change.split("_")[1])
        fn = P.family_job(variant, kind) if change == "family" else P.weighted_job(variant, kind, change, events)
        p3run.run(variant, {name: fn})
    else:
        return None
    return p3run.load(variant, name)


def main():
    v = pd.read_csv(C.OUT / "verdicts.csv")
    todo = v[(v.rule_v2 == "needs seed 43") & v.source.isin(["p06", "p06b", "p12"])]
    other = v[(v.rule_v2 == "needs seed 43") & ~v.source.isin(["p06", "p06b", "p12"])]
    if len(other):
        print("not covered here, handle separately:", list(zip(other.source, other["name"])))
    if todo.empty:
        print("nothing to repeat")
        return
    for cls in (RandomForestClassifier, xgb.XGBClassifier):
        force_seed(cls)
    p3run.oof_path = seeded_dir
    for variant in "AB":
        noise = pd.read_csv(C.OUT / "noise" / f"results_{variant}.csv")
        control = noise[noise.seed == SEED].assign(name=lambda t: "control__" + t.model).drop(columns=["model", "seed"])
        path = C.out_dir("seed43") / f"results_{variant}.csv"
        rows = control.to_dict("records")
        for r in todo.itertuples():
            rows += p3run.evaluate(variant, r.name, scores_of(r.source, variant, r.name))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(variant, r.name, "repeated", flush=True)


if __name__ == "__main__":
    main()
