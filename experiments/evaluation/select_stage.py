"""Apply the pre-registered selection rules to OOF results and record them in experiments/registry/selection.json.
   s1: feature set = highest mean(over LR/RF/XGB) of fold-mean AP lift; among sets within 0.01 of the best, the smallest.
   s2 / s2l: per model kind, the configuration with the highest fold-mean AP lift (h14)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "experiments/evaluation"))
import numpy as np, pandas as pd
from oof_analysis import summarize

SEL = ROOT / "experiments/registry/selection.json"
def load(): return json.loads(SEL.read_text()) if SEL.exists() else {}
def save(s): SEL.write_text(json.dumps(s, indent=1))

def s1(variant, method="P0"):
    df = summarize("development", variant, method, rules=True); d = df[(df.h == 14) & (df.kind.isin(["lr", "rf", "xgb"])) & (df.job.str.contains("cwTrue"))]
    d = d[d.job.str.contains("C0.1|depth10_leaf200|depth3_lr0.1_mcw20")]
    per = d.groupby(["fs", "kind"]).agg(lift=("lift", "mean"), n=("n_features", "first"), folds=("fold", "count")).reset_index()
    sc = per.groupby("fs").agg(mean_lift=("lift", "mean"), n_features=("n", "first"), folds=("folds", "min")).sort_values("mean_lift", ascending=False)
    sc = sc[sc.folds == 4]; best = sc.mean_lift.max(); pick = sc[sc.mean_lift >= best - 0.01].sort_values("n_features").index[0]
    sc.to_csv(ROOT / f"outputs/exp/metrics/s1_featureset_{variant}.csv"); per.pivot(index="fs", columns="kind", values="lift").to_csv(ROOT / f"outputs/exp/metrics/s1_featureset_bykind_{variant}.csv")
    s = load(); s.setdefault(variant, {}).update({"featureset": pick, "lstm_featureset": pick, "s1_rule": "highest mean lift; smallest set within 0.01", "s1_best_score": float(best)}); save(s)
    print(sc.round(4).to_string()); print("picked", pick)

def best_configs(variant, method="P0", lstm=False):
    df = summarize("development", variant, method, rules=False); s = load()
    fs = s[variant]["lstm_featureset" if lstm else "featureset"]
    d = df[(df.h == 14) & (df.fs == fs)]; kinds = ["lstm"] if lstm else ["lr", "rf", "xgb"]
    out = {}; rows = []
    for k in kinds:
        g = d[d.kind == k].groupby("cfg").agg(lift=("lift", "mean"), lift_min=("lift", "min"), auc=("auc", "mean"), folds=("fold", "count")).reset_index()
        g = g[g.folds == 4].sort_values("lift", ascending=False)
        if len(g): out[k] = json.loads(g.iloc[0].cfg); g["kind"] = k; rows.append(g)
    pd.concat(rows).to_csv(ROOT / f"outputs/exp/metrics/{'s2l' if lstm else 's2'}_search_{variant}.csv", index=False)
    s[variant].setdefault("best", {}).update(out); save(s); print(json.dumps(out, indent=1)); print(pd.concat(rows).round(4).head(40).to_string())

if __name__ == "__main__":
    cmd, variant = sys.argv[1], sys.argv[2]
    {"s1": lambda: s1(variant), "s2": lambda: best_configs(variant), "s2l": lambda: best_configs(variant, lstm=True)}[cmd]()
