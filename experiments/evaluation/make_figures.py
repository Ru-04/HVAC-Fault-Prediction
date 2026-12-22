"""Phase-2 figures (static PNG, outputs/exp/figures/p2_*.png), built only from saved metrics and out-of-fold scores.
   python experiments/evaluation/make_figures.py [name ...]      (no name = all; final-test figures appear only after that run)"""
import json, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "experiments/evaluation", "experiments/training"): sys.path.insert(0, str(ROOT / p))
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MET = ROOT / "outputs/exp/metrics"; FIG = ROOT / "outputs/exp/figures"; FIG.mkdir(exist_ok=True)
# colour follows the approach in every figure (fixed categorical order); rules are grey, the calendar rule violet
COL = {"rf": "#257de0", "xgb": "#f47230", "lr": "#00b894", "lstm": "#f2a600", "hybrid": "#ee7fac", "calendar": "#6a4ce2", "rule": "#9a9a9a"}
LAB = {"rf": "Random Forest", "xgb": "XGBoost", "lr": "Logistic regression", "lstm": "LSTM", "hybrid": "RF + days since fault", "calendar": "Days since last fault (rule)"}
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 140, "savefig.bbox": "tight"})

def key(name):
    n = name.replace("original_", "").replace("rule_", "")
    for k in ("hybrid", "lstm", "xgb", "rf", "lr"):
        if n.startswith(k): return k
    return "calendar" if n.startswith("calendar") else "rule"

def label(name):
    k = key(name)
    base = LAB.get(k) or name.replace("rule_", "").rsplit("_h", 1)[0] + " (rule)"
    return ("Original " + base) if name.startswith("original_") else base

def sel(v): return json.loads((ROOT / "experiments/registry/selection.json").read_text())[v]

def save(fig, name, note):
    fig.text(0.01, -0.02, note, fontsize=7, color=MUTED, ha="left", va="top", wrap=True); fig.savefig(FIG / f"p2_{name}.png"); plt.close(fig); print("wrote", name)

def ap_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    order = None
    for ax, v in zip(axes, "AB"):
        d = pd.read_csv(MET / f"horizon_perfold_{v}.csv"); d = d[d.h == 14]
        g = d.groupby("name").ap.agg(["mean", "min", "max"])
        order = order if order is not None else list(g["mean"].sort_values().index)
        y = np.arange(len(order)); g = g.loc[order]
        ax.barh(y, g["mean"], height=0.7, color=[COL[key(n)] for n in order])
        ax.errorbar(g["mean"], y, xerr=[g["mean"] - g["min"], g["max"] - g["mean"]], fmt="none", ecolor=INK, lw=0.8)
        noskill = float((d.ap - d.lift).mean()); ax.axvline(noskill, color=INK, ls=":", lw=1); ax.text(noskill, len(order) - 0.3, " no skill", fontsize=7, color=MUTED)
        for yi, val, hi in zip(y, g["mean"], g["max"]): ax.text(hi + 0.01, yi, f"{val:.2f}", va="center", fontsize=7)
        ax.set_yticks(y, [label(n) for n in order]); ax.set_xlim(0, 1); ax.set_title(f"Load variant {v}", fontsize=10); ax.set_xlabel("average precision, 14-day horizon")
    save(fig, "ap_comparison_dev", "Development chillers, held-out chillers and later period. Bar = mean of 4 folds, whisker = lowest to highest fold.")

def early_warning():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    d = pd.read_csv(MET / "dev_criteria_A_events.csv"); d = d[d.h == 14]
    order = list(d[d.budget == 0.5].sort_values("early_share").candidate)
    for ax, b in zip(axes, (0.5, 1.0)):
        g = d[d.budget == b].set_index("candidate").loc[order]; y = np.arange(len(order))
        ax.barh(y, g.early_share, height=0.7, color=[COL[key(n)] for n in order])
        ax.errorbar(g.early_share, y, xerr=[np.maximum(g.early_share - g.early_share_p5, 0), np.maximum(g.early_share_p95 - g.early_share, 0)], fmt="none", ecolor=INK, lw=0.8)
        for yi, val, hi, fa in zip(y, g.early_share, g.early_share_p95, g.fa_per_chiller_month): ax.text(hi + 0.01, yi, f"{val:.0%} ({fa:.2f})", va="center", fontsize=7)
        ax.axvline(0.5, color=INK, ls=":", lw=1); ax.set_xlim(0, 1); ax.set_yticks(y, [label(n) for n in order]); ax.set_title(f"budget {b} false alerts per chiller-month", fontsize=10); ax.set_xlabel("share of faults warned 7+ days early")
    save(fig, "early_warning_dev", "Variant A, nested operating points (threshold chosen on other folds). Whisker = 90% chiller-bootstrap interval; (x) = false alerts per chiller-month actually realised. Dotted line = 50% acceptance level.")

def horizons():
    fig, ax = plt.subplots(figsize=(6.5, 4))
    d = pd.read_csv(MET / "horizon_perfold_A.csv")
    g = d.groupby(["name", "h"]).lift.mean().unstack()
    for n in ["lr", "rf", "xgb", "lstm", "calendar", "vibration"]:
        ax.plot(range(3), g.loc[n, [3, 7, 14]], marker="o", ms=6, lw=2, color=COL[key(n)], label=label(n))
    ax.set_xticks(range(3), ["3 days", "7 days", "14 days"]); ax.set_ylabel("AP minus no-skill"); ax.set_xlabel("prediction horizon"); ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "horizons_dev", "Variant A development folds. Lift is comparable across horizons; raw AP is not.")

def feature_sets():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    order = None
    for ax, v in zip(axes, "AB"):
        g = pd.read_csv(MET / f"s1_featureset_{v}.csv").set_index("fs")
        order = order if order is not None else list(g.mean_lift.sort_values().index)
        g = g.loc[order]; y = np.arange(len(order)); ax.barh(y, g.mean_lift, height=0.7, color="#257de0")
        for yi, val, n in zip(y, g.mean_lift, g.n_features): ax.text(val + 0.004, yi, f"{val:.3f} ({int(n)})", va="center", fontsize=7)
        ax.set_yticks(y, order); ax.set_xlim(0, 0.45); ax.set_title(f"Load variant {v}", fontsize=10); ax.set_xlabel("mean AP lift (LR, RF, XGBoost)")
    save(fig, "feature_sets", "Ablation on development folds, 14-day horizon; number of features in brackets.")

def _oof(v, job, k):
    from oof_analysis import OOF, split_scores
    z = np.load(OOF / "development" / v / "P0" / job / f"fold{k}.npz", allow_pickle=True)
    return z["scores"], json.loads(str(z["info"]))["lengths"]

def _jobs(v):
    import matrix
    s = sel(v)
    return {k: matrix.jid(k, s["lstm_featureset"] if k == "lstm" else s["featureset"], c, 14) for k, c in s["best"].items()}

def pr_calibration():
    from oof_analysis import OOF
    from sklearn.metrics import precision_recall_curve, average_precision_score
    jobs = _jobs("A"); frozen = json.loads((ROOT / "experiments/registry/frozen_candidates_A.json").read_text())
    cal = {c["name"]: c["calibrator"] for c in frozen["candidates"] if c["kind"] == "model"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for kind, job in jobs.items():
        y, s = [], []
        for k in range(4):
            m = joblib.load(OOF / "development/A/P0" / f"valmeta_fold{k}.joblib"); sc, _ = _oof("A", job, k)
            yy = np.concatenate([np.nan_to_num(x["label"][14]) for x in m]); ok = np.concatenate([x["scored"][14] for x in m]) & ~np.isnan(sc); y.append(yy[ok]); s.append(sc[ok])
        y, s = np.concatenate(y), np.concatenate(s)
        pr, rc, _ = precision_recall_curve(y, s); a.plot(rc, pr, lw=2, color=COL[kind], label=f"{LAB[kind]} (AP {average_precision_score(y, s):.2f})")
        c = cal[f"{kind}_h14"]; p = np.clip(s, 1e-4, 1 - 1e-4); p = 1 / (1 + np.exp(-(c["a"] * np.log(p / (1 - p)) + c["b"])))
        bins = np.clip((p * 10).astype(int), 0, 9); use = [i for i in range(10) if (bins == i).sum() > 500]
        b.plot([p[bins == i].mean() for i in use], [y[bins == i].mean() for i in use], marker="o", ms=5, lw=2, color=COL[kind], label=LAB[kind])
    a.axhline(y.mean(), color=INK, ls=":", lw=1); a.set_xlabel("recall (rows)"); a.set_ylabel("precision"); a.set_ylim(0, 1.02); a.legend(frameon=False, fontsize=7)
    b.plot([0, 1], [0, 1], color=INK, ls=":", lw=1); b.set_xlabel("predicted probability (after sigmoid calibration)"); b.set_ylabel("observed share"); b.legend(frameon=False, fontsize=7)
    save(fig, "pr_and_calibration_dev", "Variant A, pooled out-of-fold rows. Calibrators here are fitted on the same pooled rows (the nested figures are in outputs/exp/metrics/calib_A_*.csv).")

def risk_timeline():
    from oof_analysis import OOF
    job = _jobs("A")["rf"]; frozen = json.loads((ROOT / "experiments/registry/frozen_candidates_A.json").read_text())
    op = [c for c in frozen["candidates"] if c["name"] == "rf_h14"][0]["alert"]["0.5"]
    from phase2 import alerts
    m = joblib.load(OOF / "development/A/P0/valmeta_fold1.joblib"); sc, lens = _oof("A", job, 1); parts = np.split(sc, np.cumsum(lens)[:-1])
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharey=True)
    for ax, it, s in zip(axes, m[:3], parts[:3]):
        sm = alerts.smooth(s, alerts.SMOOTH[op["smoothing"]]); t = it["times"]
        ax.plot(t, sm, lw=1, color=COL["rf"]); ax.axhline(op["threshold"], color=INK, ls=":", lw=1)
        for o in it["onsets"][14]:
            ax.axvline(t[o], color="#ec4647", lw=1.2); ax.axvspan(t[max(o - 14 * 96, 0)], t[o], color="#ec4647", alpha=0.08)
        ax.set_title(f"{it['cid']} (not used in training)", fontsize=9); ax.set_ylabel("RF risk score")
    fig.tight_layout()
    save(fig, "risk_timelines_dev", "First three held-out chillers of fold 1, chosen by order, not by result. Red line = fault onset, shading = 14 days before it, dotted = alert threshold.")

def lead_times():
    fig, ax = plt.subplots(figsize=(8, 4))
    e = pd.read_csv(MET / "frozen_pilot_A_events.csv"); e = e[(e.h == 14) & (e.budget == 0.5)]
    names = [n for n in ["lr_h14", "rf_h14", "xgb_h14", "lstm_h14", "rule_calendar_h14", "rule_vibration_z_h14"] if n in set(e.candidate)]
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        d = e[e.candidate == n]; got = d.lead_days.dropna()
        ax.scatter(got, i + rng.uniform(-0.18, 0.18, len(got)), s=22, color=COL[key(n)], edgecolor="white", linewidth=0.8)
        ax.text(14.6, i, f"{d.lead_days.isna().sum()} of {len(d)} missed", va="center", fontsize=7, color=MUTED)
    ax.axvline(7, color=INK, ls=":", lw=1); ax.set_yticks(range(len(names)), [label(n) for n in names]); ax.set_xlim(0, 18); ax.set_xlabel("warning lead before onset (days); dotted = 7-day early-warning mark")
    save(fig, "lead_times_pilot", "Pilot fleet (independent of development), frozen models and thresholds, 0.5 false-alert budget. One dot per warned fault.")

def cleaning():
    q = pd.read_csv(MET / "x5_cleaning_quality_development.csv").set_index(["issue", "method"])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    parts = [("removed_or_corrected", "removed or corrected", "#257de0"), ("flagged_but_kept", "flagged but kept", "#f2a600"), ("missed", "missed", "#ec4647")]
    for ax, issue, title in ((a, "frozen", "Stuck-sensor cells"), (b, "outlier", "Spike cells")):
        g = q.loc[issue]; bottom = np.zeros(len(g))
        for col, lab, colr in parts:
            ax.bar(g.index, g[col], bottom=bottom, color=colr, label=lab, width=0.7, edgecolor="white", linewidth=1.5); bottom += g[col].to_numpy()
        for x, v in enumerate(g["missed"]): ax.text(x, bottom[x] * 1.01, f"{int(v)}", ha="center", fontsize=7, color="#c23334")
        ax.set_title(f"{title}: {int(g.injected.iloc[0]):,} injected\n(red number = missed)", fontsize=9)
    a.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(1.1, -0.1), ncol=3)
    g = q.loc["genuine_readings"]; c.bar(g.index, g.changed_or_removed, color="#9a9a9a", width=0.7)
    for x, v in enumerate(g.changed_or_removed): c.text(x, v * 1.01, f"{int(v)}", ha="center", fontsize=7)
    c.set_title(f"Genuine readings altered (of {g.total.iloc[0] / 1e6:.1f} million)", fontsize=9)
    fig.tight_layout()
    save(fig, "cleaning_quality", "Development chillers, variant A, scored against the simulator's corruption log. Missing and invalid cells (not shown) were all handled by every method.")

def original_vs_new():
    rows = []
    for v in "AB": rows.append(pd.read_csv(MET / f"frozen_final_test_{v}_summary.csv").assign(variant=v))
    d = pd.concat(rows); d = d[(d.h == 14) & d.budget.isna()]
    order = [n for n in ["original_rf_h14", "original_xgb_h14", "original_lstm_h14", "rule_vibration_z_h14", "rule_vibration_h14", "rule_calendar_h14", "lr_h14", "lstm_h14", "xgb_h14", "rf_h14", "hybrid_rf_calendar_h14"] if n in set(d.candidate)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, v in zip(axes, "AB"):
        g = d[d.variant == v].set_index("candidate").loc[order]; y = np.arange(len(order))
        ax.barh(y, g.ap, height=0.7, color=[COL[key(n)] for n in order], hatch=["///" if n.startswith("original") else "" for n in order], edgecolor="white")
        for yi, val in zip(y, g.ap): ax.text(val + 0.01, yi, f"{val:.2f}", va="center", fontsize=7)
        ax.axvline(float(g.prevalence.median()), color=INK, ls=":", lw=1); ax.set_xlim(0, 1); ax.set_yticks(y, [label(n) for n in order]); ax.set_title(f"Load variant {v}", fontsize=10); ax.set_xlabel("average precision, 14 days")
    save(fig, "final_test_ap", "Sealed final-test chillers, single evaluation. Hatched = original Phase-1 models applied unchanged. Dotted = no-skill level.")

def final_confusion():
    d = pd.read_csv(MET / "frozen_final_test_A_summary.csv"); d = d[(d.h == 14) & (d.budget == 0.5)].set_index("candidate")
    names = [n for n in ["original_rf_h14", "rule_calendar_h14", "lr_h14", "rf_h14", "xgb_h14", "lstm_h14"] if n in d.index]
    fig, axes = plt.subplots(1, len(names), figsize=(2.3 * len(names), 2.6))
    for ax, n in zip(axes, names):
        r = d.loc[n]; m = np.array([[r.tn, r.fp], [r.fn, r.tp]]); share = m / m.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2): ax.text(j, i, f"{share[i, j]:.0%}\n{int(m[i, j]):,}", ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["quiet", "alarm"]); ax.set_yticks([0, 1], ["no fault ahead", "fault ahead"] if ax is axes[0] else ["", ""]); ax.set_title(label(n), fontsize=8)
    fig.tight_layout()
    save(fig, "final_test_confusion", "Row-level (15-minute) confusion at the frozen 0.5-budget threshold, variant A; percentages are of each actual class.")

ALL = [ap_comparison, early_warning, horizons, feature_sets, pr_calibration, risk_timeline, lead_times, cleaning, original_vs_new, final_confusion]

if __name__ == "__main__":
    want = sys.argv[1:]
    for f in ALL:
        if want and f.__name__ not in want: continue
        try: f()
        except FileNotFoundError as e: print("skipped", f.__name__, "- missing", Path(e.filename).name)
        except Exception: print("FAILED", f.__name__); traceback.print_exc()
