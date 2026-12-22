"""Brief section 16: combinations of saved out-of-fold scores. Sensor-only and calendar hybrids are kept apart.
   python phase3/src/ensembles.py A [extra=name ...] | decide
Each member is sigmoid-calibrated on the other folds; `mean` averages the calibrated probabilities, `stack` is a logistic
regression on their logits fitted on the other folds' out-of-fold rows (cross-fitted). Members named with extra= must have
saved out-of-fold scores under phase3/outputs/oof."""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import p3common as C
import p3run

logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def member(variant, name):
    return C.scores(variant, name) if name in ("rf", "xgb", "lr", "lstm", "calendar") else p3run.load(variant, name)


def calibrated(scores, meta, folds):
    """Sigmoid fitted on the other folds, applied to every row that has a score."""
    out = [None] * len(scores)
    for k in C.FOLDS:
        tr = [i for i in np.flatnonzero(folds != k)]
        ok = [meta[i]["scored"][14] & ~np.isnan(scores[i]) for i in tr]
        x = np.concatenate([scores[i][m] for i, m in zip(tr, ok)]); y = np.concatenate([meta[i]["label"][14][m] for i, m in zip(tr, ok)]).astype(int)
        if x.min() >= 0 and x.max() <= 1:
            x = logit(x); f = logit
        else:                                   # the calendar rule is not a probability
            f = lambda v: v
        clf = LogisticRegression(C=1e6, max_iter=500).fit(x[:, None], y)
        for i in np.flatnonzero(folds == k):
            s = np.full(len(scores[i]), np.nan, "float32"); m = ~np.isnan(scores[i])
            s[m] = clf.predict_proba(f(scores[i][m])[:, None])[:, 1]; out[i] = s
    return out


def combine(members, meta, folds, how):
    stacks = [np.vstack([m[i] for m in members]) for i in range(len(meta))]
    if how == "mean":
        return [s.mean(axis=0).astype("float32") for s in stacks]          # NaN if any member has no score
    out = [None] * len(meta)
    for k in C.FOLDS:
        tr = np.flatnonzero(folds != k)
        ok = [meta[i]["scored"][14] & ~np.isnan(stacks[i]).any(axis=0) for i in tr]
        X = np.hstack([logit(stacks[i][:, m]) for i, m in zip(tr, ok)]).T
        y = np.concatenate([meta[i]["label"][14][m] for i, m in zip(tr, ok)]).astype(int)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
        for i in np.flatnonzero(folds == k):
            good = ~np.isnan(stacks[i]).any(axis=0)
            s = np.full(stacks[i].shape[1], np.nan, "float32"); s[good] = clf.predict_proba(logit(stacks[i][:, good]).T)[:, 1]; out[i] = s
    return out


def main(variant, extra):
    out = C.out_dir("ensembles")
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    groups = {"rf+xgb": ("rf", "xgb"), "rf+lstm": ("rf", "lstm"), "xgb+lstm": ("xgb", "lstm"), "rf+xgb+lr": ("rf", "xgb", "lr"),
              "calendar_hybrid_rf+calendar": ("rf", "calendar")}
    for name in extra:
        groups[f"rf+{name}"] = ("rf", name)
    cache = {}
    rows = []
    for name in ("rf", "xgb", "lstm"):
        rows += p3run.evaluate(variant, f"single_{name}", C.scores(variant, name))
    for label, names in groups.items():
        for n in names:
            if n not in cache:
                cache[n] = calibrated(member(variant, n), meta, folds)
        for how in ("mean", "stack"):
            rows += p3run.evaluate(variant, f"{label}__{how}", combine([cache[n] for n in names], meta, folds, how))
        pd.DataFrame(rows).to_csv(out / f"results_{variant}.csv", index=False)
        print(label, "done", flush=True)


def decide():
    out = C.out_dir("ensembles")
    t = pd.concat([pd.read_csv(out / f"results_{v}.csv") for v in "AB"])
    rows = []
    for name in sorted(set(t.name)):
        if name.startswith("single_"):
            continue
        # the strongest individual member is the control
        members = name.split("__")[0].replace("calendar_hybrid_", "").split("+")
        singles = [f"single_{m}" for m in members if f"single_{m}" in set(t.name)]
        control = max(singles, key=lambda s: t[(t.name == s) & (t.budget == .5)].ap.mean())
        detail, kept = p3run.compare(t, control, name)
        rows += [{"experiment": "ensemble", "change": name, "control": control, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "decide":
        decide()
    else:
        main(sys.argv[1], [a.split("=", 1)[1] for a in sys.argv[2:]])
