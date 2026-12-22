"""Shared read-only access to the Phase 2 development predictions. Data only through the guarded Phase 2 loaders."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training", "phase3/src"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
import joblib, numpy as np, pandas as pd
import matrix
from oof_analysis import OOF, rule_arrays, split_scores
from phase2 import alerts, fleet

OUT = ROOT / "phase3" / "outputs"
FOLDS = (0, 1, 2, 3)
KINDS = ("rf", "xgb", "lr", "lstm")
SELECTION = json.loads((ROOT / "experiments/registry/selection.json").read_text())


def out_dir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def job(variant, kind, h=14):
    sel = SELECTION[variant]
    return matrix.jid(kind, sel["lstm_featureset" if kind == "lstm" else "featureset"], sel["best"][kind], h)


def meta(variant):
    """One record per (fold, held-out chiller), 24 in all."""
    out = []
    for k in FOLDS:
        for m in joblib.load(OOF / "development" / variant / "P0" / f"valmeta_fold{k}.joblib"):
            out.append({**m, "fold": k})
    return out


def scores(variant, name, h=14):
    """Saved out-of-fold scores aligned with meta(variant). name: rf, xgb, lr, lstm, hybrid, calendar."""
    out = []
    for k in FOLDS:
        if name == "calendar":
            out += rule_arrays("development", variant, "P0", k)["calendar"]
            continue
        j = "ens__hyb_rf_cal" if name == "hybrid" else job(variant, name, h)
        z = np.load(OOF / "development" / variant / "P0" / j / f"fold{k}.npz", allow_pickle=True)
        out += split_scores(z["scores"], json.loads(str(z["info"]))["lengths"])
    return out


def units(variant, sc, h=14):
    out = []
    for m, s in zip(meta(variant), sc):
        u = alerts.make_unit(m["fold"], m["cid"], s, m["fault"], m["onsets"][h], m["label"][h], m["scored"][h], h)
        u["label"] = np.nan_to_num(u["label"])
        out.append(u)
    return out


def rows(variant, sc, h=14):
    """Per unit: (label, score) of the scored rows."""
    out = []
    for m, s in zip(meta(variant), sc):
        ok = m["scored"][h] & ~np.isnan(s)
        out.append((m["label"][h][ok].astype(int), np.asarray(s, dtype="float64")[ok]))
    return out


# ------------------------------------------------------------------------------------------------- alert statistics
def alert_stats(us, n_thr=30):
    """(combos, stats[combo, unit, stat], f1 tie-break) on a threshold grid taken from the score distribution (no labels used)."""
    thr = {}
    for sm in alerts.SMOOTH:
        v = np.concatenate([u["score"][sm][u["scored"]] for u in us])
        v = v[~np.isnan(v)]
        thr[sm] = np.unique(np.quantile(v, np.linspace(0.5, 0.999, n_thr)))
    cl = alerts.combos(thr)
    return cl, alerts.compute_stats(us, cl), alerts.f1_table(us, cl)


def col(name):
    return alerts.STAT.index(name)


def describe(tot):
    """Operational summary of stats rows [unit, stat]."""
    s = alerts.summarize(tot, np.ones(len(tot), bool))
    true = float(tot[:, col("detected")].sum() + tot[:, col("duplicate")].sum())
    false = float(tot[:, col("false")].sum())
    s["alert_precision"] = true / (true + false) if true + false else np.nan
    s["true_alerts"] = true
    return s


def nested(cl, stats, folds, choose):
    """Apply to each fold the configuration that `choose(stats, mask)` picks on the OTHER folds. Returns (stats [unit, stat], chosen)."""
    tot = np.zeros((len(folds), len(alerts.STAT)))
    chosen = {}
    for k in sorted(set(folds)):
        tr, te = folds != k, folds == k
        j = choose(stats, tr)
        chosen[int(k)] = None if j is None else cl[j]
        if j is None:        # nothing qualified on the calibration folds: raise no alerts
            for c in ("faults", "rows", "scored_rows"):
                tot[te, col(c)] = stats[0][te, col(c)]
        else:
            tot[te] = stats[j][te]
    return tot, chosen
