"""Temporal versus equipment generalisation. For each protocol-P fold ONE model (18 training chillers, data before the cut) is scored on
  known_later   : its own training chillers, rows from the cut on          (new time, known equipment)
  unseen_same   : held-out chillers, rows before cut - 14 d                (new equipment, training period)
  unseen_later  : held-out chillers, rows from the cut on                  (new equipment and new time; the development headline)
Changed operating conditions are measured separately on the stress set.  Lift (AP - prevalence) is compared because prevalence differs.
   python experiments/diagnostics/generalisation.py A  ->  outputs/exp/metrics/generalisation_<v>.csv"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import numpy as np, pandas as pd
from phase2 import fleet, feats, models, metrics, baselines, frozen_eval as FE

def main(variant):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    chillers = fleet.load_set("development", variant, "P0"); rows = []
    for k in range(4):
        fold = fleet.get_fold("development", variant, "P0", k); cut = fold["cut"]
        sets = feats.feature_sets(fold["dictionary"])
        items = fleet.build_items(chillers, fold["params"]); meta = FE.valmeta(items)
        scores = {}
        for kind, cfg in sel["best"].items():
            f, _ = models.fit_model(kind, cfg, fold, sets[sel["lstm_featureset" if kind == "lstm" else "featureset"]])
            scores[kind] = f.predict_items(items)
        for name in ("vibration", "calendar"):
            scores["rule_" + name] = [baselines.rule_scores(chillers[it["cid"]]["data"])[name][it["start_pos"]:] for it in items]
        for case, held, window in (("known_later", False, lambda t: t >= cut), ("unseen_same", True, lambda t: t < cut - pd.Timedelta(days=14)),
                                   ("unseen_later", True, lambda t: t >= cut)):
            pick = [i for i, it in enumerate(items) if (it["cid"] in fold["held"]) == held]
            sub = []
            for i in pick:
                m = meta[i]; times = items[i]["times"][items[i]["offset"]:]
                sub.append({**m, "scored": {h: m["scored"][h] & np.asarray(window(times)) for h in fleet.HORIZONS}})
            for name, s in scores.items():
                y, v, _ = metrics.pooled(sub, [s[i] for i in pick], 14); r = metrics.row_summary(y, v)
                rows.append({"fold": k, "case": case, "model": name, "chillers": len(pick), "rows": len(y), "prevalence": r["no_skill"], "ap": r["ap"], "lift": r["lift"], "auc": r["auc"]})
        pd.DataFrame(rows).to_csv(ROOT / f"outputs/exp/metrics/generalisation_{variant}.csv", index=False)
        print("fold", k, flush=True)
    d = pd.DataFrame(rows)
    print(d.groupby(["model", "case"])[["lift", "auc", "prevalence"]].mean().round(3).to_string())

if __name__ == "__main__":
    main(sys.argv[1])
