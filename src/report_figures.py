"""Model evaluation figures (milestone M6, and M7 if the seed-100 results exist).

    python src/report_figures.py

Reads saved results and the frozen models; changes nothing.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve

import eda  # noqa: F401  (shared plot style)
from features import feature_set
from modeling import (KINDS, MODELS, NAMES, ROOT, VARIANTS, available, development_data, info, load, load_model)
from preprocessing import load_raw
from generate_data import load_config

FIGURES = ROOT / "outputs" / "figures"
METRICS = ROOT / "outputs" / "metrics"
MODEL_COLORS = {"rf": "#257de0", "xgb": "#f47230", "lstm": "#00b894"}
GREY, INK = "#9a9a9a", "#333333"
ORDER = ["rf|all", "xgb|all", "lstm|all", "vibration threshold", "COP threshold", "supply temperature threshold",
         "output per load threshold", "always alert", "fixed schedule"]
LABELS = {"rf|all": "Random Forest", "xgb|all": "XGBoost", "lstm|all": "LSTM", "vibration threshold": "Vibration rule",
          "COP threshold": "COP rule", "supply temperature threshold": "Supply temp. rule",
          "output per load threshold": "Output/load rule", "always alert": "Always alert",
          "fixed schedule": "Fixed schedule"}


def color(approach):
    return MODEL_COLORS.get(approach.split("|")[0], GREY)


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.png")
    plt.close(figure)
    print(name)


def predictions(name):
    return pd.read_csv(ROOT / "outputs" / "predictions" / f"{name}_predictions.csv", parse_dates=["timestamp"])


def comparison(results, name):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True)
    y = np.arange(len(ORDER))
    for row, budget in enumerate([0.5, 1.0]):
        part = results[results["budget"] == budget].set_index("approach").reindex(ORDER)
        panels = [("early", "faults warned at least 7 days early"), ("detected", "faults warned at all"),
                  ("false_alerts_per_month", "false alerts per month")]
        for ax, (column, title) in zip(axes[row], panels):
            ax.barh(y, part[column], color=[color(a) for a in ORDER], height=0.7)
            for i, value in enumerate(part[column]):
                if not np.isnan(value):
                    ax.text(value, i, f" {value:.1f}" if value % 1 else f" {value:.0f}", va="center", fontsize=8)
            ax.set_title(f"{title}\n(validation budget {budget} per month)")
            if column == "false_alerts_per_month":
                ax.axvline(budget, color=INK, ls=":", lw=1)
            else:
                ax.set_xlim(0, part["faults"].max() + 0.5)
        axes[row, 0].set_yticks(y, [LABELS[a] for a in ORDER])
    axes[0, 0].invert_yaxis()
    fig.tight_layout()
    save(fig, name)


def pr_curves(table, results, name, baselines):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    scored = {NAMES[k]: (table[table["model"] == NAMES[k]], MODEL_COLORS[k]) for k in KINDS}
    for model, (part, tint) in scored.items():
        part = part[(part["scored"] == 1) & part["score"].notna()]
        precision, recall, _ = precision_recall_curve(part["label"].astype(int), part["score"])
        ap = results[(results["model"] == model) & (results["variant"] == "all")]["average_precision"].iloc[0]
        ax.plot(recall, precision, color=tint, label=f"{model} (AP {ap:.2f})")
    first = table[table["model"] == NAMES["rf"]]
    truth = first[(first["scored"] == 1) & first["score"].notna()]["label"].astype(int)
    for label, style in [("vibration threshold", "--"), ("output per load threshold", "-.")]:
        values = baselines[label]
        precision, recall, _ = precision_recall_curve(truth, values)
        ap = results[results["approach"] == label]["average_precision"].iloc[0]
        ax.plot(recall, precision, color=GREY, ls=style, lw=1.2, label=f"{LABELS[label]} (AP {ap:.2f})")
    ax.axhline(truth.mean(), color=INK, ls=":", lw=1, label=f"no skill ({truth.mean():.2f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-recall on scored {'seed-100' if name.endswith('stress') else 'test'} timestamps")
    ax.legend(loc="lower left")
    save(fig, name)


def confusion(results, name):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for row, budget in enumerate([0.5, 1.0]):
        for ax, kind in zip(axes[row], KINDS):
            r = results[(results["approach"] == f"{kind}|all") & (results["budget"] == budget)].iloc[0]
            matrix = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=float)
            share = matrix / matrix.sum(axis=1, keepdims=True)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{int(matrix[i, j]):,}\n{share[i, j]:.0%}", ha="center", va="center",
                            color="white" if share[i, j] > 0.55 else INK)
            ax.set_xticks([0, 1], ["no alarm", "alarm"])
            ax.set_yticks([0, 1], ["no fault soon", "fault within 14 d"])
            ax.grid(False)
            ax.set_title(f"{NAMES[kind]}, budget {budget}")
    fig.suptitle("Confusion matrices on test timestamps (score above threshold; share of each true class)")
    fig.tight_layout()
    save(fig, name)


def timeline(table, frozen, name):
    fig, axes = plt.subplots(3, 1, figsize=(13, 7.5), sharex=True)
    for ax, kind in zip(axes, KINDS):
        part = table[table["model"] == NAMES[kind]].set_index("timestamp")
        point = frozen["approaches"][f"{kind}|all"]["budgets"]["0.5"]
        ax.plot(part.index, part["score"], color=MODEL_COLORS[kind], lw=0.8)
        ax.axhline(point["threshold"], color=INK, ls=":", lw=1)
        ax.fill_between(part.index, 0, 1, where=part["label"] == 1, color="#f2a600", alpha=0.15, lw=0)
        ax.fill_between(part.index, 0, 1, where=part["fault"] == 1, color=INK, alpha=0.55, lw=0)
        ax.fill_between(part.index, 1.02, 1.09, where=part["alert_open_0.5"] == 1, color=MODEL_COLORS[kind], lw=0)
        for start in part.index[part["new_alert_0.5"] == 1]:
            ax.plot(start, 1.14, "v", color=INK, ms=6, clip_on=False)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("risk score")
        ax.set_title(f"{NAMES[kind]}: threshold {point['threshold']:.2f}, k = {point['k']}", loc="left")
    fig.suptitle("Predicted risk and alerts (shaded: fault within 14 days; dark: Fault = 1; "
                 "bar: alert open; triangle: notification; dotted: threshold)")
    fig.tight_layout()
    save(fig, name)


def leads(per_fault, name, period="test"):
    events = list(dict.fromkeys(per_fault["event"]))
    approaches = [a for a in ORDER if a in set(per_fault["approach"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, budget in zip(axes, [0.5, 1.0]):
        for i, approach in enumerate(approaches):
            for j, event in enumerate(events):
                row = per_fault[(per_fault["approach"] == approach) & (per_fault["budget"] == budget)
                                & (per_fault["event"] == event)].iloc[0]
                x = j + (i - len(approaches) / 2) * 0.09
                if pd.isna(row["lead_days"]):
                    ax.plot(x, -0.6, "x", color=color(approach), ms=6)
                else:
                    ax.plot(x, row["lead_days"], "o", color=color(approach), ms=6)
                    if approach not in ("rf|all", "xgb|all", "lstm|all"):
                        ax.plot(x, row["lead_days"], "o", color="white", ms=2.5)
        ax.axhline(7, color=INK, ls=":", lw=1)
        kinds = per_fault.drop_duplicates("event").set_index("event")["type"]
        ax.set_xticks(range(len(events)), [f"{e}\n{kinds[e].replace('_', ' ')}" for e in events])
        ax.set_title(f"validation budget {budget} per month")
        ax.set_ylim(-1.2, 15)
    axes[0].set_ylabel("warning lead time, days (x = missed)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=MODEL_COLORS[k], label=NAMES[k]) for k in KINDS]
    handles.append(plt.Line2D([], [], marker="o", ls="", color=GREY, label="simple rules"))
    fig.suptitle(f"Warning lead time for each {period} fault (dotted line: the 7-day target)")
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.945))
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save(fig, name)


def ablation(frozen, results):
    variants = ["all", "no_ratio", "no_load"]
    names = ["all features", "no capacity\nratios", "no load-derived\nfeatures"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(3)
    for offset, kind in zip([-0.27, 0, 0.27], KINDS):
        validation = [frozen["approaches"][f"{kind}|{v}"]["average_precision"] for v in variants]
        test = results[(results["budget"] == 0.5)].set_index("approach")
        keys = [f"{kind}|{v}" for v in variants]
        for ax, values in zip(axes, [validation, test.loc[keys, "average_precision"], test.loc[keys, "early"]]):
            ax.bar(x + offset, values, width=0.25, color=MODEL_COLORS[kind], label=NAMES[kind])
    for ax, title in zip(axes, ["validation average precision", "test average precision",
                                "test faults warned early (budget 0.5)"]):
        ax.set_xticks(x, names)
        ax.set_title(title)
    axes[1].axhline(results["positive_share"].dropna().iloc[0], color=INK, ls=":", lw=1)
    axes[0].axhline(frozen["validation_positive_share"], color=INK, ls=":", lw=1)
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[2].set_ylim(0, 3.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "21_ablation")


def forest_importance():
    data, targets, features, _ = development_data()
    rows = (targets["split"] == "val").to_numpy() & targets["scored"].to_numpy() & available(data)
    columns = info("rf")["variants"]["all"]["features"]
    model = load_model("rf", "all")
    X, y = features.loc[rows, columns].iloc[::4], targets.loc[rows, "label"].astype(int).iloc[::4]
    result = permutation_importance(model, X, y, scoring="average_precision", n_repeats=5, random_state=42, n_jobs=4)
    table = pd.DataFrame({"impurity": model.feature_importances_, "permutation_on_validation": result.importances_mean},
                         index=columns)
    table.to_csv(METRICS / "rf_importance.csv", lineterminator="\n")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, column, title in zip(axes, table.columns, ["impurity (training)", "permutation: drop in validation AP"]):
        top = table[column].sort_values(ascending=False).head(15)[::-1]
        ax.barh(top.index, top.values, color=MODEL_COLORS["rf"], height=0.7)
        ax.set_title(title)
    fig.suptitle("Random Forest feature importance (association in this data, not physical cause)")
    fig.tight_layout()
    save(fig, "22_rf_importance")


def boosting_shap(frozen, table):
    raw = load_raw()
    data, targets, features, _ = load(raw, load_config()["splits"])
    columns = frozen["approaches"]["xgb|all"]["features"]
    model = load_model("xgb", "all")
    test = (targets["split"] == "test").to_numpy() & targets["scored"].to_numpy()
    explainer = shap.TreeExplainer(model)
    sample = features.loc[test, columns].iloc[::6]
    explanation = explainer(sample)
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    figure = plt.gcf()
    figure.set_size_inches(8, 6)
    plt.title("XGBoost SHAP values on test rows (contribution to the model's log-odds)")
    save(figure, "23_xgb_shap_summary")

    part = table[table["model"] == NAMES["xgb"]].set_index("timestamp")
    true_alerts = part.index[(part["new_alert_0.5"] == 1) & (part["label"] == 1)]
    moment = true_alerts[0] if len(true_alerts) else part.loc[part["label"] == 1, "score"].idxmax()
    one = explainer(features.loc[[moment], columns])
    shap.plots.waterfall(one[0], max_display=12, show=False)
    figure = plt.gcf()
    figure.set_size_inches(8, 5.5)
    kind = "first true alert" if len(true_alerts) else "highest score before a fault"
    plt.title(f"One prediction explained: {moment:%d %b %Y %H:%M} ({kind}), score {part.loc[moment, 'score']:.2f}")
    save(figure, "24_xgb_shap_one")
    importance = pd.Series(np.abs(explanation.values).mean(axis=0), index=columns).sort_values(ascending=False)
    importance.to_csv(METRICS / "xgb_shap_mean_abs.csv", header=["mean_abs_shap"], lineterminator="\n")


def lstm_curves():
    details = info("lstm")["variants"]["all"]
    history = details["history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    epochs = np.arange(1, len(history["loss"]) + 1)
    for ax, key, title in zip(axes, ["loss", "pr_auc"], ["binary cross-entropy", "PR-AUC"]):
        ax.plot(epochs, history[key], color="#257de0", marker="o", ms=4, label="training")
        ax.plot(epochs, history[f"val_{key}"], color="#f47230", marker="o", ms=4, label="validation")
        ax.axvline(details["best_epoch"], color=INK, ls=":", lw=1)
        ax.set_title(title)
        ax.set_xlabel("epoch (dotted: weights kept)")
    axes[0].legend()
    units, weighted = details["settings"]["units"], details["settings"]["weighted"]
    fig.suptitle(f"LSTM training ({units} units, {'weighted' if weighted else 'unweighted'} loss)")
    fig.tight_layout()
    save(fig, "25_lstm_loss")


def calibration(name="test"):
    values = json.loads((METRICS / f"{name}_calibration.json").read_text())
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color=INK, ls=":", lw=1, label="perfect")
    for kind in KINDS:
        bins = values[kind]["bins"]
        ax.plot([b["mean_score"] for b in bins], [b["observed_share"] for b in bins], marker="o", ms=5,
                color=MODEL_COLORS[kind], label=f"{NAMES[kind]} (Brier {values[kind]['brier']:.2f})")
    ax.set_xlabel("mean predicted score in bin")
    ax.set_ylabel("share of rows with a fault within 14 days")
    ax.set_title(f"Calibration on test rows (constant guess: Brier {values['rf']['brier_of_constant_share']:.2f})")
    ax.legend()
    save(fig, "26_calibration")


def main():
    frozen = json.loads((MODELS / "frozen.json").read_text())
    results = pd.read_csv(METRICS / "test_results.csv")
    table = predictions("test")

    raw = load_raw()
    data, targets, _, _ = load(raw, load_config()["splits"])
    from modeling import baseline_scores
    rows = ((targets["split"] == "test").to_numpy() & targets["scored"].to_numpy() & available(data))
    baselines = {name: score[rows] for name, score in baseline_scores(data, available(data)).items()}

    comparison(results, "16_test_comparison")
    pr_curves(table, results, "17_test_precision_recall", baselines)
    confusion(results, "18_test_confusion")
    timeline(table, frozen, "19_test_risk_timeline")
    leads(pd.read_csv(METRICS / "test_per_fault.csv"), "20_test_lead_times")
    ablation(frozen, results)
    forest_importance()
    boosting_shap(frozen, table)
    lstm_curves()
    calibration()

    if (METRICS / "stress_results.csv").exists():
        stress = pd.read_csv(METRICS / "stress_results.csv")
        comparison(stress, "27_stress_comparison")
        timeline(predictions("stress"), frozen, "28_stress_risk_timeline")
        leads(pd.read_csv(METRICS / "stress_per_fault.csv"), "29_stress_lead_times", "seed-100")


if __name__ == "__main__":
    main()
