"""P30: is the label design what limits early warning?  Horizon-specific and band-specific Random Forests, a precursor-core feature set and a
minimum-leaf check, all with the frozen Random Forest settings (except the leaf check), features = Phase 2 set + 39 degradation features, seed 42.
   python phase3/src/p30_horizon.py A|B [job ...]   ->  phase3/outputs/p30/{results,matrix}_{A,B}.csv, dev OOF scores in outputs/oof/{v}/<job>__rf
Targets (onset = start of a labelled fault; rows inside a fault or its recovery are never scored):
  h7          an onset in (t, t+7 d]
  h14         an onset in (t, t+14 d]                         (the project target; the final model)
  h30         an onset in (t, t+30 d]
  band7_14    an onset in (t+7, t+14 d] and none in (t, t+7]; rows with an onset inside 7 days are dropped (their label would contradict)
  band14_30   an onset in (t+14, t+30 d] and none in (t, t+14]; rows with an onset inside 14 days are dropped
Every model is also scored as an alert score under the unchanged 14-day alert protocol (p3run.evaluate)."""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score
import p3common as C
import p3run
from phase2 import labels, models

PCORE = ["l_vib_level_m14", "l_vib_level_slope14", "l_vib_level_sd14", "l_vib_variability_m14", "l_vib_variability_sd14", "l_indoor_warm_m14", "l_indoor_warm_slope14", "l_supply_warm_m14"]
TARGETS = ("h7", "band7_14", "h14", "band14_30", "h30")
JOBS = {"h7": "h7", "h30": "h30", "band7_14": "band7_14", "band14_30": "band14_30", "pcore": "h14", "leaf50": "h14"}


def target(lab, name):
    """lab: {h: (label, scored, onsets)} for one chiller -> (y, ok) arrays over all rows."""
    l7, s7, _ = lab[7]; l14, s14, _ = lab[14]; l30, s30, _ = lab[30]
    if name == "h7":
        return l7, s7
    if name == "h14":
        return l14, s14
    if name == "h30":
        return l30, s30
    if name == "band7_14":
        ok = s14 & (np.nan_to_num(l7) == 0)
        return np.where(ok, l14, np.nan), ok
    ok = s30 & (np.nan_to_num(l14) == 0)
    return np.where(ok, l30, np.nan), ok


def main(variant, names):
    out = C.out_dir("p30")
    chillers = C.fleet.load_set("development", variant, "P0")
    lab = {cid: {h: labels.label_table(ch["data"]["Fault"], ch["data"]["is_gap"], h) for h in (7, 14, 30)} for cid, ch in chillers.items()}
    jobs = [n for n in JOBS if not names or n in names]
    cfg0 = C.SELECTION[variant]["best"]["rf"]
    for k, fold in p3run.folds_with_extras(variant):
        g = p3run.feature_groups(fold)
        base = list(dict.fromkeys(g["base"] + g["degradation"]))
        tr = fold["train"]
        bands = out / f"labels_{variant}_fold{k}.joblib"
        if not bands.exists():                                   # validation labels of every target, once per fold
            rec = []
            for it in fold["val"]:
                a = it["start_pos"]; row = {"cid": it["cid"]}
                for t in TARGETS:
                    y, ok = target(lab[it["cid"]], t); row[t] = (y[a:], ok[a:])
                rec.append(row)
            joblib.dump(rec, bands, compress=3)
        for name in jobs:
            p = p3run.oof_path(variant, f"{name}__rf") / f"fold{k}.joblib"
            if p.exists():
                continue
            Y = np.full(len(tr), np.nan)
            for cid in tr["_chiller"].unique():
                rows = np.flatnonzero(tr["_chiller"].to_numpy() == cid); pos = tr["_pos"].to_numpy()[rows]
                y, ok = target(lab[cid], JOBS[name]); Y[rows] = np.where(ok[pos], y[pos], np.nan)
            cols = base + (PCORE if name == "pcore" else [])
            cfg = {**cfg0, "leaf": 50} if name == "leaf50" else cfg0
            m, info = models.fit_model("rf", cfg, {"train": tr.assign(_y14=Y), "train_chillers": fold["train_chillers"]}, cols, h=14, seed=42, n_jobs=2)
            joblib.dump(m.predict_items(fold["val"]), p, compress=3)
            print(variant, f"{name}__rf", "fold", k, f"{info['train_s']:.0f}s", flush=True)
    score(variant)


def score(variant):
    out = C.out_dir("p30")
    sets = {"original (h14, 53 features)": C.scores(variant, "rf"), "final (h14, +degradation)": p3run.load(variant, "plus_degradation__rf")}
    for n in JOBS:
        sets[n] = p3run.load(variant, f"{n}__rf") if all((p3run.oof_path(variant, f"{n}__rf") / f"fold{k}.joblib").exists() for k in C.FOLDS) else None
    meta = C.meta(variant)
    rec = [r for k in C.FOLDS for r in joblib.load(out / f"labels_{variant}_fold{k}.joblib")]
    assert [r["cid"] for r in rec] == [m["cid"] for m in meta]
    matrix = []
    for name, sc in sets.items():
        if sc is None:
            continue
        for t in TARGETS:
            y, s = [], []
            for r, x in zip(rec, sc):
                yy, ok = r[t]; n = min(len(yy), len(x)); ok = ok[:n] & ~np.isnan(x[:n]); y.append(yy[:n][ok].astype(int)); s.append(x[:n][ok])
            y, s = np.concatenate(y), np.concatenate(s)
            matrix.append({"variant": variant, "scores_of": name, "target": t, "rows": len(y), "no_skill": y.mean(), "ap": AP(y, s), "auc": roc_auc_score(y, s)})
    pd.DataFrame(matrix).to_csv(out / f"matrix_{variant}.csv", index=False)
    rows = []
    for name, sc in sets.items():
        if sc is not None and name in JOBS:
            rows += p3run.evaluate(variant, f"{name}__rf", sc)
    res = pd.concat([pd.read_csv(C.OUT / "p20" / f"results_{variant}.csv").drop_duplicates(["name", "budget"], keep="last").query("name in ['control__rf','plus_degradation__rf']"), pd.DataFrame(rows)])
    res.to_csv(out / f"results_{variant}.csv", index=False)
    print("scored", variant, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
