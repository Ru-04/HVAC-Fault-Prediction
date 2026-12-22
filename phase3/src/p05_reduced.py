"""P05: does dropping load-derived (or other) features really help? Exploratory; nothing is selected on a test set.
   python phase3/src/p05_reduced.py trees A | trees B | lstm A   ->  phase3/outputs/p05/{mode}_{variant}.csv
Protocols
  one_chiller   train on ONE development chiller (the shape of the original seed-100 observation), repeated for 12 chillers
  all24         train on all 24 development chillers
Every model is scored on the same 30 independent chillers (pilot and three replicate fleets), never used for fitting.
Reference parameters of the features are fitted on the training chiller(s) only. Settings are the Phase 2 selected ones; XGBoost
on one chiller has no early-stopping split, so it uses a fixed 150 trees. Rows already written are skipped on restart."""
import sys, time
if __name__ == "__main__":
    import tensorflow, keras  # noqa: F401,E401
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score
import p3common as C
import features as F
from phase2 import feats, models

TEST_SETS = ("pilot", "rep1", "rep2", "rep3")


def tree_sets(dic):
    s = feats.feature_sets(dic)
    tags = dic.set_index("feature")["tags"].fillna("")
    group = dic.set_index("feature")["group"]
    no_load = lambda cols: [c for c in cols if not {"load", "capacity_ratio"} & set(tags[c].split())]
    return {"raw9": s["F1_raw"], "raw_no_load": no_load(s["F1_raw"]), "original70": s["F0_original70"], "no_capacity_ratio": s["F5_no_capacity_ratio"],
            "no_load": s["F6_no_load"], "physical": s["F2_physical"], "physical_no_load": no_load(s["F2_physical"]),
            "historical53": s["F3_historical"], "historical_no_load": no_load(s["F3_historical"]),
            "equipment_only": [c for c in s["F8_enhanced"] if str(group[c]).startswith("comm_") or group[c] == "calendar"],
            "original70_plus_equipment": s["F8_enhanced"]}


def fit_tree(kind, variant, fold, cols, single):
    cfg = dict(C.SELECTION[variant]["best"][kind])
    if kind == "xgb" and single:
        import xgboost as xgb
        X, y, _ = models._train_xy(fold, cols, 14)
        m = xgb.XGBClassifier(n_estimators=150, learning_rate=cfg["lr"], max_depth=cfg["depth"], min_child_weight=cfg["mcw"], subsample=0.8, colsample_bytree=0.6,
                              reg_lambda=5.0, scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1) if cfg["cw"] else 1.0, n_jobs=2, random_state=42).fit(X, y)
        return models.Fitted("xgb", cols, m)
    return models.fit_model(kind, cfg, fold, cols, h=14, seed=42, n_jobs=2)[0]


def score(items, preds):
    rows = []
    for it, s in zip(items, preds):
        sc = it["scored"][14][it["offset"]:]; lab = it["label"][14][it["offset"]:]
        ok = sc & ~np.isnan(s)
        y = lab[ok].astype(int)
        if y.sum() and (y == 0).sum():
            rows.append({"test": it["cid"], "rows": int(ok.sum()), "prevalence": float(y.mean()), "ap": float(AP(y, s[ok])), "auc": float(roc_auc_score(y, s[ok]))})
    return rows


def main(mode, variant):
    out = C.out_dir("p05") / f"{mode}_{variant}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["protocol", "train", "model", "features"])
    have = set(zip(done.protocol, done.train, done.model, done.features))
    rows = done.to_dict("records")
    dev = C.fleet.load_set("development", variant, "P0")
    test = {}
    for st in TEST_SETS:
        for cid, ch in C.fleet.load_set(st, variant, "P0").items():
            test[f"{st}:{cid}"] = ch
    train_ids = sorted(dev)[::2]                                   # 12 chillers, every second one
    jobs = [("one_chiller", c, [c]) for c in (train_ids if mode == "trees" else train_ids[:8])] + [("all24", "all", sorted(dev))]
    for protocol, tag, members in jobs:
        kinds = ("rf", "xgb", "lr") if mode == "trees" else ("lstm",)
        if mode == "trees":
            names = list(tree_sets_names)
        else:
            names = ["raw9", "raw_no_load", "original_lstm_inputs", "original_lstm_inputs_no_load"]
        if all((protocol, tag, k, n) in have for k in kinds for n in names):
            continue
        t0 = time.time()
        fold = C.fleet.build_final({c: dev[c] for c in members}, test)
        sets = tree_sets(fold["dictionary"])
        if mode == "lstm":
            sets = {"raw9": sets["raw9"], "raw_no_load": sets["raw_no_load"],
                    "original_lstm_inputs": models.lstm_columns(fold["dictionary"], sets["original70"]),
                    "original_lstm_inputs_no_load": models.lstm_columns(fold["dictionary"], sets["no_load"])}
        for kind in kinds:
            for name, cols in sets.items():
                if (protocol, tag, kind, name) in have:
                    continue
                if mode == "trees":
                    m = fit_tree(kind, variant, fold, cols, protocol == "one_chiller")
                else:
                    cfg = dict(C.SELECTION[variant]["best"]["lstm"])
                    if protocol == "one_chiller":
                        cfg.update({"all_chillers": True, "frac": 1.0})          # one chiller: no held-out chiller to stop on
                    m = models.lstm_fit(cfg, fold, cols, 14, 42)[0]
                for r in score(fold["val"], m.predict_items(fold["val"])):
                    rows.append({"protocol": protocol, "train": tag, "model": kind, "features": name, "n_features": len(m.cols), **r})
                pd.DataFrame(rows).to_csv(out, index=False)
        print(mode, variant, protocol, tag, f"{time.time() - t0:.0f}s", flush=True)


tree_sets_names = ("raw9", "raw_no_load", "original70", "no_capacity_ratio", "no_load", "physical", "physical_no_load", "historical53", "historical_no_load",
                   "equipment_only", "original70_plus_equipment")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
