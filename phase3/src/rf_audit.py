"""Directive of 2026-12-22, phase 1: which random forest settings are the most CONSISTENT, from results that already exist?
   python phase3/src/rf_audit.py A|B  ->  phase3/outputs/rf_audit/configs_{A,B}.csv
Scores the 12 Phase 2 random forest settings (depth 6/10/14, leaf 50/200/500, class weight on/off... only the grid actually saved:
F3_historical, horizon 14) from their saved out-of-fold scores. Nothing is refitted. For each: fold-mean and pooled AP, worst fold,
AP per chiller (mean, spread, worst, share of chillers where it beats the frozen setting), and the nested 0.5-budget alert result."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP
import p3common as C
import p3run
import matrix
from oof_analysis import split_scores
import json

DEPTHS, LEAVES = (6, 10, 14), (50, 200, 500)


def configs():
    return [{"cw": cw, "depth": d, "leaf": l, "trees": 200} for cw in (False, True) for d in DEPTHS for l in LEAVES]


def scores(variant, cfg):
    j = matrix.jid("rf", "F3_historical", cfg, 14)
    out = []
    for k in C.FOLDS:
        z = np.load(C.OOF / "development" / variant / "P0" / j / f"fold{k}.npz", allow_pickle=True)
        out += split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])
    return out


def main(variant):
    frozen = C.SELECTION[variant]["best"]["rf"]
    ref = None
    rows = []
    for cfg in configs():
        try:
            sc = scores(variant, cfg)
        except FileNotFoundError:
            continue
        rs = C.rows(variant, sc)
        per_chiller = np.array([AP(y, s) if y.sum() else np.nan for y, s in rs])
        if cfg == frozen:
            ref = per_chiller
        r = p3run.evaluate(variant, "x", sc)
        for b in r:
            if b["budget"] == .5:
                folds_ap = [b[f"ap_fold{k}"] for k in C.FOLDS]
                rows.append({"variant": variant, **{f"cfg_{k}": v for k, v in cfg.items()}, "is_frozen": cfg == frozen, "ap_foldmean": b["ap"], "ap_pooled": b["ap_pooled"],
                             "ap_worst_fold": min(folds_ap), "ap_chiller_mean": float(np.nanmean(per_chiller)), "ap_chiller_std": float(np.nanstd(per_chiller)),
                             "ap_chiller_worst": float(np.nanmin(per_chiller)), "early7_share": b["early7_share"], "detected_share": b["detected_share"],
                             "alert_precision": b["alert_precision"], "fa_per_chiller_month": b["fa_per_chiller_month"], "time_in_alert": b["time_in_alert"],
                             "ts_precision": b["precision"], "ts_recall": b["recall"], "brier": b["brier_calibrated"], "_pc": per_chiller})
        print(variant, cfg, "done", flush=True)
    t = pd.DataFrame(rows)
    ref = t[t.is_frozen]._pc.iloc[0]
    t["share_chillers_beating_frozen"] = [float(np.nanmean(pc > ref)) for pc in t._pc]
    t = t.drop(columns="_pc")
    t.to_csv(C.out_dir("rf_audit") / f"configs_{variant}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
