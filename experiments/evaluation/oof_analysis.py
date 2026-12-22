"""Summarise out-of-fold scores of finished jobs: row-level metrics per fold + simple rules. Writes outputs/exp/metrics/oof_<set>_<variant>_<method>.csv"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
import joblib, numpy as np, pandas as pd
from phase2 import fleet, metrics, baselines

OOF = ROOT / "outputs/exp/oof"; MET = ROOT / "outputs/exp/metrics"

def split_scores(vec, lengths):
    return np.split(vec, np.cumsum(lengths)[:-1])

_RULE_CACHE = {}
def rule_arrays(set_name, variant, method, k):
    """Rule scores of the held-out chillers of fold k (cached in memory and on disk: avoids reloading the cleaned fleet)."""
    key = (set_name, variant, method, k)
    if key in _RULE_CACHE: return _RULE_CACHE[key]
    path = ROOT / "outputs" / "exp" / "cache" / f"rules_{set_name}_{variant}_{method}_{k}.joblib"
    if path.exists():
        _RULE_CACHE[key] = joblib.load(path); return _RULE_CACHE[key]
    chillers = fleet.load_set(set_name, variant, method)
    held = fleet.groups(sorted(chillers))[k]; cut = pd.Timestamp(fleet.CUTS[k]); out = {}
    for c in held:
        d = chillers[c]["data"]; start = int(np.searchsorted(d.index, cut))
        for name, arr in baselines.rule_scores(d).items():
            out.setdefault(name, []).append(arr[start:])
    joblib.dump(out, path, compress=1); _RULE_CACHE[key] = out
    return out

def summarize(set_name="development", variant="A", method="P0", folds=(0, 1, 2, 3), stage_filter=None, rules=True):
    root = OOF / set_name / variant / method; rows = []
    for k in folds:
        mp = root / f"valmeta_fold{k}.joblib"
        if not mp.exists(): continue
        meta = joblib.load(mp)
        for jdir in sorted(p for p in root.iterdir() if p.is_dir()):
            f = jdir / f"fold{k}.npz"
            if not f.exists(): continue
            z = np.load(f, allow_pickle=True); info = json.loads(str(z["info"])); j = info["job"]
            y, s, c = metrics.pooled(meta, split_scores(z["scores"], info["lengths"]), j["h"])
            rows.append({"job": j["id"], "kind": j["kind"], "fs": j["fs"], "cfg": json.dumps(j["cfg"], sort_keys=True), "h": j["h"], "fold": k, **metrics.row_summary(y, s),
                         "rows": len(y), "train_s": info["train_s"], "predict_s": info["predict_s"], "n_features": info["n_features"]})
        if rules:
            ra = rule_arrays(set_name, variant, method, k)
            for name, arrs in ra.items():
                for h in fleet.HORIZONS:
                    y, s, c = metrics.pooled(meta, arrs, h)
                    rows.append({"job": f"rule__{name}__h{h}", "kind": "rule", "fs": "-", "cfg": "{}", "h": h, "fold": k, **metrics.row_summary(y, s), "rows": len(y), "train_s": 0, "predict_s": 0, "n_features": 0})
    df = pd.DataFrame(rows)
    df.to_csv(MET / f"oof_{set_name}_{variant}_{method}.csv", index=False)
    return df

def table(df, h=14):
    d = df[df.h == h]
    g = d.groupby("job").agg(kind=("kind", "first"), fs=("fs", "first"), folds=("fold", "count"), ap=("ap", "mean"), lift=("lift", "mean"), lift_min=("lift", "min"),
                              auc=("auc", "mean"), train_s=("train_s", "mean")).sort_values("lift", ascending=False)
    return g

if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else "A"; m = sys.argv[2] if len(sys.argv) > 2 else "P0"
    folds = [int(x) for x in sys.argv[3:]] or [0, 1, 2, 3]
    df = summarize("development", v, m, folds)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(table(df).round(3).head(40).to_string())
