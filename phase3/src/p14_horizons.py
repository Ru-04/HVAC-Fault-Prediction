"""P14 (multi-horizon) and P15 (discrete-time hazard), development folds, Phase 2 features. The primary target stays 14 days.
   python phase3/src/p14_horizons.py A  ->  phase3/outputs/p14/{horizons,events,monotonic}_A.csv
  independent   one model per horizon 1, 3, 7, 14 days
  hazard        one model: P(onset in interval | none before), intervals (0,1] (1,3] (3,7] (7,14]; P(within h) = 1 - prod(1 - hazard)
  stacked14     logistic regression on the four independent scores, fitted on the other folds, for the 14-day label"""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, roc_auc_score
import p3common as C
import p3run
from phase2 import labels, models

HS = (1, 3, 7, 14)
KINDS = ("rf", "xgb")


def main(variant):
    out = C.out_dir("p14")
    chillers = C.fleet.load_set("development", variant, "P0")
    lab = {}
    for cid, ch in chillers.items():
        lab[cid] = {h: labels.label_table(ch["data"]["Fault"], ch["data"]["is_gap"], h) for h in HS}
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    start_of = {}
    for k in C.FOLDS:
        fold = C.fleet.get_fold("development", variant, "P0", k)
        base = p3run.feature_groups(fold)["base"]
        for it in fold["val"]:
            start_of[it["cid"]] = it["start_pos"]
        tr = fold["train"]
        Y = {h: np.full(len(tr), np.nan) for h in HS}
        for cid in tr["_chiller"].unique():
            rows = np.flatnonzero(tr["_chiller"].to_numpy() == cid); pos = tr["_pos"].to_numpy()[rows]
            for h in HS:
                l, scored, _ = lab[cid][h]
                Y[h][rows] = np.where(scored[pos], l[pos], np.nan)
        for kind in KINDS:
            names = [f"independent_h{h}__{kind}" for h in HS] + [f"hazard_h{h}__{kind}" for h in HS]
            if all((p3run.oof_path(variant, n) / f"fold{k}.joblib").exists() for n in names):
                continue
            cfg = C.SELECTION[variant]["best"][kind]
            for h in HS:
                t = tr.assign(_y14=Y[h])
                model, _ = models.fit_model(kind, cfg, {"train": t, "train_chillers": fold["train_chillers"]}, base, h=14, seed=42, n_jobs=2)
                joblib.dump(model.predict_items(fold["val"]), p3run.oof_path(variant, f"independent_h{h}__{kind}") / f"fold{k}.joblib", compress=3)
            parts = []
            lower = None
            for j, h in enumerate(HS):                   # row at risk for interval j if no onset within the lower bound
                at_risk = ~np.isnan(Y[h]) & ((Y[lower] == 0) if lower else True)
                parts.append(tr.loc[at_risk, base + ["_chiller"]].assign(interval=np.float32(j), _y14=Y[h][at_risk]))
                lower = h
            long = pd.concat(parts)
            model, _ = models.fit_model(kind, cfg, {"train": long, "train_chillers": fold["train_chillers"]}, base + ["interval"], h=14, seed=42, n_jobs=2)
            survive = None
            for j, h in enumerate(HS):
                items = [{**it, "X": it["X"].assign(interval=np.float32(j))} for it in fold["val"]]
                haz = model.predict_items(items)
                survive = [1 - z for z in haz] if survive is None else [a * (1 - z) for a, z in zip(survive, haz)]
                joblib.dump([(1 - a).astype("float32") for a in survive], p3run.oof_path(variant, f"hazard_h{h}__{kind}") / f"fold{k}.joblib", compress=3)
        print(variant, "fold", k, "done", flush=True)
    rows, mono, events = [], [], []
    for kind in KINDS:
        sc = {(m, h): p3run.load(variant, f"{m}_h{h}__{kind}") for m in ("independent", "hazard") for h in HS}
        for (m, h), s in sc.items():
            ys, ss, per_fold = [], [], {k: ([], []) for k in C.FOLDS}
            for u, x in zip(meta, s):
                l, scored, _ = lab[u["cid"]][h]
                a = start_of[u["cid"]]; l, scored = l[a:], scored[a:]
                ok = scored & ~np.isnan(x)
                per_fold[u["fold"]][0].append(l[ok].astype(int)); per_fold[u["fold"]][1].append(x[ok])
            y = np.concatenate([v for k in C.FOLDS for v in per_fold[k][0]]); p = np.concatenate([v for k in C.FOLDS for v in per_fold[k][1]])
            rows.append({"variant": variant, "model": kind, "method": m, "horizon_days": h, "no_skill": y.mean(), "ap_pooled": AP(y, p), "roc_auc": roc_auc_score(y, p),
                         "ap_foldmean": float(np.mean([AP(np.concatenate(per_fold[k][0]), np.concatenate(per_fold[k][1])) for k in C.FOLDS]))})
        for m in ("independent", "hazard"):
            bad = total = 0
            for i in range(len(meta)):
                stack = np.vstack([sc[(m, h)][i] for h in HS]); ok = ~np.isnan(stack).any(axis=0)
                bad += int((np.diff(stack[:, ok], axis=0) < -1e-6).any(axis=0).sum()); total += int(ok.sum())
            mono.append({"variant": variant, "model": kind, "method": m, "share_of_rows_with_a_shorter_horizon_more_likely": bad / total})
        # stacking of the four independent scores for the 14-day label
        rs = [C.rows(variant, sc[("independent", h)]) for h in HS]
        logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        stacked = [None] * len(meta)
        for k in C.FOLDS:
            tr_i = np.flatnonzero(folds != k)
            X = np.vstack([np.column_stack([logit(rs[j][i][1]) for j in range(4)]) for i in tr_i]); y = np.concatenate([rs[3][i][0] for i in tr_i])
            clf = LogisticRegression(C=1.0, max_iter=500).fit(X, y)
            for i in np.flatnonzero(folds == k):
                full = np.column_stack([logit(sc[("independent", h)][i]) for h in HS]); ok = ~np.isnan(full).any(axis=1)
                s = np.full(len(full), np.nan, "float32"); s[ok] = clf.predict_proba(full[ok])[:, 1]; stacked[i] = s
        joblib.dump(stacked, p3run.oof_path(variant, f"stacked14__{kind}") / "all.joblib", compress=3)
        for name, s in (("control", C.scores(variant, kind)), ("hazard14", sc[("hazard", 14)]), ("stacked14", stacked)):
            events += p3run.evaluate(variant, f"{name}__{kind}", s)
        pd.DataFrame(rows).to_csv(out / f"horizons_{variant}.csv", index=False)
        pd.DataFrame(mono).to_csv(out / f"monotonic_{variant}.csv", index=False)
        pd.DataFrame(events).to_csv(out / f"events_{variant}.csv", index=False)
    print("scored", flush=True)


def decide():
    out = C.out_dir("p14")
    t = pd.concat([pd.read_csv(out / f"events_{v}.csv") for v in "AB"])
    rows = []
    for n in ("hazard14", "stacked14"):
        for k in KINDS:
            detail, kept = p3run.compare(t, f"control__{k}", f"{n}__{k}")
            rows += [{"experiment": "P15" if n == "hazard14" else "P14", "change": n, "model": k, **d, "kept_v1": kept} for d in detail]
    pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    decide() if sys.argv[1] == "decide" else main(sys.argv[1])
