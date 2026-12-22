"""Fold-mean row-level metrics of the selected configuration per model kind and of the simple rules, for horizons 3/7/14.
   python experiments/evaluation/horizon_table.py A  ->  outputs/exp/metrics/horizon_table_A.csv (+ per-fold csv)"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "experiments/evaluation"))
import pandas as pd
from oof_analysis import summarize

def main(variant, method="P0"):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    df = summarize("development", variant, method, rules=True)
    keep = []
    for kind, cfg in sel["best"].items():
        fs = sel["lstm_featureset"] if kind == "lstm" else sel["featureset"]
        m = (df.kind == kind) & (df.fs == fs) & (df.cfg == json.dumps(cfg, sort_keys=True))
        keep.append(df[m])
    keep.append(df[df.kind == "rule"])
    d = pd.concat(keep)
    d["name"] = d.apply(lambda r: r.kind if r.kind != "rule" else r.job.split("__")[1], axis=1)
    d.to_csv(ROOT / f"outputs/exp/metrics/horizon_perfold_{variant}.csv", index=False)
    g = d.groupby(["name", "h"]).agg(folds=("fold", "count"), ap=("ap", "mean"), noskill=("prevalence", "mean") if "prevalence" in d else ("ap", "mean"),
                                    lift=("lift", "mean"), lift_min=("lift", "min"), lift_max=("lift", "max"), auc=("auc", "mean")).reset_index()
    g.to_csv(ROOT / f"outputs/exp/metrics/horizon_table_{variant}.csv", index=False)
    pd.set_option("display.width", 220)
    print(g.round(3).sort_values(["h", "lift"], ascending=[True, False]).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1])
