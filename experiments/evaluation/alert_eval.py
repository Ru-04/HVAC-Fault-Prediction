"""Event-level (operational) evaluation of candidate score sets on the protocol-P out-of-fold units, with operating points chosen
(a) on all OOF units (pooled, optimistic) and (b) NESTED: chosen on the other three folds and applied to the held-out fold.
Candidates: {"name": ("job", job_id) | ("rule", rule_name)}."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments" / "evaluation"))
import joblib, numpy as np, pandas as pd
from phase2 import alerts, metrics, fleet
from oof_analysis import OOF, rule_arrays, split_scores

MET = ROOT / "outputs/exp/metrics"

def candidate_scores(set_name, variant, method, spec, k, meta_len):
    kind, ref = spec
    if kind == "rule":
        return rule_arrays(set_name, variant, method, k)[ref]
    z = np.load(OOF / set_name / variant / method / ref / f"fold{k}.npz", allow_pickle=True)
    return split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])

def build_units(set_name, variant, method, spec, h, folds=(0, 1, 2, 3)):
    units = []
    for k in folds:
        meta = joblib.load(OOF / set_name / variant / method / f"valmeta_fold{k}.joblib")
        sc = candidate_scores(set_name, variant, method, spec, k, None)
        for m, s in zip(meta, sc):
            units.append(alerts.make_unit(k, m["cid"], s, m["fault"], m["onsets"][h], m["label"][h], m["scored"][h], h))
            units[-1]["label"] = np.nan_to_num(units[-1]["label"])
    return units

def evaluate(set_name, variant, method, name, spec, h=14, budgets=(0.5, 1.0), n_thr=30):
    units = build_units(set_name, variant, method, spec, h)
    thr = {}
    for sm in alerts.SMOOTH:
        v = np.concatenate([u["score"][sm][u["scored"]] for u in units]); v = v[~np.isnan(v)]
        thr[sm] = np.unique(np.quantile(v, np.linspace(0.5, 0.999, n_thr)))
    cl = alerts.combos(thr); stats = alerts.compute_stats(units, cl); f1 = alerts.f1_table(units, cl)
    fold_ids = np.array([u["fold"] for u in units]); out, ev_rows = [], []
    for b in budgets:
        i = alerts.select(stats, cl, f1, np.ones(len(units), bool), b)
        sel = dict(zip(["smoothing", "threshold", "k", "close_h"], cl[i])) if i is not None else {"smoothing": None}
        row = {"candidate": name, "h": h, "budget": b, "mode": "pooled_in_sample", **sel, **(alerts.summarize(stats[i], np.ones(len(units), bool)) if i is not None else {})}
        out.append(row)
        tot = np.zeros((len(units), len(alerts.STAT))); chosen = []
        for k in sorted(set(fold_ids)):
            tr, te = fold_ids != k, fold_ids == k
            j = alerts.select(stats, cl, f1, tr, b)
            chosen.append(None if j is None else {"fold": int(k), "smoothing": cl[j][0], "threshold": float(cl[j][1]), "k": cl[j][2], "close_h": cl[j][3]})
            if j is not None: tot[te] = stats[j][te]
        out.append({"candidate": name, "h": h, "budget": b, "mode": "nested_leave_one_fold_out", "chosen": json.dumps(chosen), **alerts.summarize(tot, np.ones(len(units), bool))})
        if i is not None and b == budgets[0]:       # per-event leads at the pooled selection
            sm, t, k, c = cl[i]
            for u in units:
                row_, leads, _, _ = alerts.evaluate_unit(u, t, k, c, sm, want_leads=True)
                for o, l in zip(u["onsets"], leads):
                    ev_rows.append({"candidate": name, "h": h, "fold": u["fold"], "chiller": u["chiller"], "onset_row": int(o), "lead_days": l})
    return out, ev_rows, (units, cl, stats, f1)

if __name__ == "__main__":
    variant, method = sys.argv[1], sys.argv[2]
    specs = json.loads(sys.argv[3]); tag = sys.argv[4]
    rows, evs = [], []
    for name, spec in specs.items():
        o, e, _ = evaluate("development", variant, method, name, tuple(spec)); rows += o; evs += e
        print(name, [(r["mode"][:6], r["budget"], round(r.get("early_share", np.nan), 2), round(r.get("fa_per_chiller_month", np.nan), 2)) for r in o], flush=True)
    pd.DataFrame(rows).to_csv(MET / f"alerts_{variant}_{method}_{tag}.csv", index=False); pd.DataFrame(evs).to_csv(MET / f"alert_events_{variant}_{method}_{tag}.csv", index=False)
