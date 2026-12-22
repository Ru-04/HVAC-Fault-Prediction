"""The ONE ensemble of the revised plan: calibrated mean of three members (execution_plan_v2.md). No stacking, no other combinations.
   python phase3/src/ensemble_final.py A|B seed rf_name xgb_name lstm_name   ->  phase3/outputs/ensembles/final_{variant}.csv
Member names are out-of-fold directories (e.g. plus_degradation__rf  ew__xgb  EVENT__lstm).  For seeds other than 42 the
seed-specific copies are used: seeds/oof/seed<N>/<variant>/<name> for RF and XGBoost, <name>43-style directories for the LSTM.
The combined scores are saved as folds under oof/<variant>/ens_final_s<seed>__mean so the usual tools can load them."""
import sys
import joblib, numpy as np, pandas as pd
import p3common as C
import p3run
import ensembles as E


def load_member(variant, name, seed):
    if seed == 42:
        return p3run.load(variant, name)
    if name.endswith("__lstm"):
        return p3run.load(variant, f"{name}{seed}")
    out = []
    for k in C.FOLDS:
        out += joblib.load(C.OUT / "seeds" / "oof" / f"seed{seed}" / variant / name / f"fold{k}.joblib")
    return out


def main(variant, seed, names):
    meta = C.meta(variant); folds = np.array([m["fold"] for m in meta])
    members = [E.calibrated(load_member(variant, n, seed), meta, folds) for n in names]
    combined = E.combine(members, meta, folds, "mean")
    tag = f"ens_final_s{seed}__mean"
    for k in C.FOLDS:
        joblib.dump([combined[i] for i in np.flatnonzero(folds == k)], p3run.oof_path(variant, tag) / f"fold{k}.joblib", compress=3)
    rows = [{**r, "seed": seed, "members": "+".join(names)} for r in p3run.evaluate(variant, tag, combined)]
    out = C.out_dir("ensembles") / f"final_{variant}.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    old = old[old.name != tag] if len(old) else old
    pd.concat([old, pd.DataFrame(rows)]).to_csv(out, index=False)
    print(variant, tag, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
