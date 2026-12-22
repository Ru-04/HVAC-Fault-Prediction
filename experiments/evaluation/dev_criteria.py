"""Development-side check of the pre-registered criteria (plan.md §9) on protocol-P out-of-fold scores: chiller bootstrap (10,000) of
AP(model) - AP(best rule), fold-by-fold wins, and NESTED event-level results at 0.5 and 1.0 false alerts per chiller-month.
   python experiments/evaluation/dev_criteria.py A  ->  outputs/exp/metrics/dev_criteria_<v>_{boot,events,folds}.csv"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import joblib, numpy as np, pandas as pd
import matrix, alert_eval
from oof_analysis import OOF, rule_arrays, split_scores
from phase2 import alerts, frozen_eval as FE

MET = ROOT / "outputs/exp/metrics"; FOLDS = (0, 1, 2, 3)

def main(variant, method="P0"):
    sel = json.loads((ROOT / "experiments/registry/selection.json").read_text())[variant]
    perfold = pd.read_csv(MET / f"horizon_perfold_{variant}.csv")
    meta, sc = [], {}
    for k in FOLDS: meta += joblib.load(OOF / "development" / variant / method / f"valmeta_fold{k}.joblib")
    def job_scores(job):
        out = []
        for k in FOLDS:
            z = np.load(OOF / "development" / variant / method / job / f"fold{k}.npz", allow_pickle=True)
            out += split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])
        return out
    rules = {k: rule_arrays("development", variant, method, k) for k in FOLDS}
    boot, events, folds = [], [], []
    for h in (14, 7, 3):
        jobs = {kind: matrix.jid(kind, sel["lstm_featureset"] if kind == "lstm" else sel["featureset"], cfg, h) for kind, cfg in sel["best"].items()}
        if h == 14: jobs["hybrid_rf_calendar"] = "ens__hyb_rf_cal"
        d = perfold[(perfold.kind == "rule") & (perfold.h == h)].groupby("name").ap.mean().sort_values(ascending=False)
        refs = {"strict": d.index[0], "sensor_only": [n for n in d.index if n != "calendar"][0]}
        scored = {n: (None, job_scores(j)) for n, j in jobs.items()}
        for r in set(refs.values()): scored[r] = (None, [a for k in FOLDS for a in rules[k][r]])
        for n, j in jobs.items():
            for rk, r in refs.items():
                boot.append({"ref_kind": rk, **FE.paired_bootstrap(meta, scored, n, r, h)})
        # fold wins on AP
        for n, j in jobs.items():
            from sklearn.metrics import average_precision_score as AP
            for k in FOLDS:
                m = joblib.load(OOF / "development" / variant / method / f"valmeta_fold{k}.joblib")
                lens = [len(x["fault"]) for x in m]; y = np.concatenate([np.nan_to_num(x["label"][h]) for x in m]); ok = np.concatenate([x["scored"][h] for x in m])
                z = np.load(OOF / "development" / variant / method / j / f"fold{k}.npz", allow_pickle=True); s = z["scores"]; okk = ok & ~np.isnan(s)
                row = {"candidate": n, "h": h, "fold": k, "ap": AP(y[okk], s[okk])}
                for rk, r in refs.items():
                    rs = np.concatenate(rules[k][r]); row[f"ap_{rk}"] = AP(y[okk], np.nan_to_num(rs[okk])); row[f"wins_{rk}"] = bool(row["ap"] > row[f"ap_{rk}"])
                folds.append(row)
        # nested event-level results
        cands = {n: ("job", j) for n, j in jobs.items()}
        cands.update({f"rule_{r}": ("rule", r) for r in ("calendar", "vibration", "vibration_z", "supply_temp", "supply_temp_z", "COP", "COP_z", "output_per_load", "output_per_load_z")})
        for n, spec in cands.items():
            _, _, (units, cl, stats, f1) = alert_eval.evaluate("development", variant, method, n, spec, h=h)
            fold_ids = np.array([u["fold"] for u in units])
            for b in (0.5, 1.0):
                tot = np.zeros((len(units), len(alerts.STAT)))
                for k in FOLDS:
                    j = alerts.select(stats, cl, f1, fold_ids != k, b)
                    te = fold_ids == k
                    if j is not None: tot[te] = stats[j][te]
                    else:
                        for name in ("faults", "rows", "scored_rows"): tot[te, alerts.STAT.index(name)] = stats[0][te, alerts.STAT.index(name)]
                events.append({"candidate": n, "h": h, "budget": b, **alerts.summarize(tot, np.ones(len(units), bool)), **FE.event_bootstrap(tot)})
            print(h, n, [(e["budget"], round(e["early_share"], 3), round(e["fa_per_chiller_month"], 2)) for e in events[-2:]], flush=True)
        pd.DataFrame(boot).to_csv(MET / f"dev_criteria_{variant}_boot.csv", index=False)
        pd.DataFrame(events).to_csv(MET / f"dev_criteria_{variant}_events.csv", index=False)
        pd.DataFrame(folds).to_csv(MET / f"dev_criteria_{variant}_folds.csv", index=False)

if __name__ == "__main__":
    main(sys.argv[1])
