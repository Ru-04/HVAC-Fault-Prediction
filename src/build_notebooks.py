"""Build and execute the notebooks, so each one can be regenerated from the code.

    python src/build_notebooks.py 01 02     # any of 01 02 03 04
"""

import sys
from pathlib import Path

import nbclient
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = """import sys, json
sys.path.insert(0, "../src")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
ROOT = __import__("pathlib").Path("..")"""


def write(name, cells):
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
    nb = nbf.v4.new_notebook(cells=cells, metadata=meta)
    path = ROOT / "notebooks" / f"{name}.ipynb"
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbf.write(nb, path)
    print(path.name, "executed:", sum(c.cell_type == "code" for c in nb.cells), "code cells")


def exploration():
    cells = [md("""# 01. Data exploration and quality (milestone M3)

Sensor analysis uses the **training period only** (2026-01-01 to 2026-11-24). Validation and test signals are not explored.
Plotting code is in `src/eda.py`, cleaning in `src/preprocessing.py`, numbers in `src/dataset_checks.py`.
The data is synthetic (version v2): patterns below show what was simulated, not how real chillers behave."""),
    code("""import sys, json
sys.path.insert(0, "../src")
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import eda
c = eda.context()
checks = json.loads((eda.ROOT / "outputs/metrics/dataset_checks_v2.json").read_text())
def show(name):
    figure = eda.FIGURES[name](c)
    display(figure)
    plt.close(figure)""")]

    def section(title, figure, text):
        cells.extend([md(f"## {title}"), code(f'show("{figure}")'), md(text)])

    cells += [md("## Class imbalance"), code('pd.DataFrame(checks["labels_by_split"]).T')]
    section("Raw fault rows versus the prediction label", "14_fault_and_label_share",
    """`Fault = 1` covers 3.4 to 4.1% of rows, but 37 to 47% of scored rows have an onset in the next 14 days. The imbalance problem in the raw column is not the imbalance the model sees. Average precision must be read against these shares, and heavy class weighting is unlikely to be needed. Test it, do not assume it.""")
    section("Healthy versus degrading distributions", "01_healthy_vs_degraded",
    """COP shifts down, and supply air and vibration gain long upper tails, but the bulk of every sensor overlaps. A reading in the middle of a range does not say which state the machine is in. The models need history and context, not a single current value.""")
    section("Correlation", "02_correlation",
    """Outdoor temperature drives load (0.92), power (0.95) and COP (-0.90). Raw values mostly reflect weather, so features should compare a reading with what is expected under the same conditions. The strong collinearity will split feature importance between related columns. Vibration depends much less on weather, so it adds separate information.""")
    section("Daily and seasonal patterns", "03_daily_seasonal",
    """Load and power peak in mid-afternoon, and the warm season sits well above the cool one. COP is lowest when it is hottest. A fixed threshold on raw COP or power would confuse weather with deterioration.""")
    section("Fault timeline", "04_fault_timeline",
    """Vibration rises before the three mechanical faults and supply air before both cooling faults. COP falls before the heat transfer faults. All three signals also move at times when no fault follows. Supply air before E03 is partly hidden by a set-point reduction in its last days.""")
    section("Scenario 1: normal operation", "05_scenario_normal",
    """Daily cycles are smooth with sensor noise, and power tracks load. Weekends differ little from weekdays because the building is occupied round the clock.""")
    section("Scenario 2: mechanical degradation", "06_scenario_mechanical",
    """Vibration level and spread rise together, then fall after maintenance. Speed differs: E04 climbs in 6 days, E06 over 25. COP falls clearly before E01, weakly before E04 and hardly at all before E06, so vibration carries this type. E04 cannot be warned 7 days ahead.""")
    section("Scenario 3: heat transfer degradation", "07_scenario_heat_transfer",
    """COP declines over weeks, with partial recoveries. Output per load barely moves before E02 and E08, so that ratio is not a general detector. The starting COP differs by season (about 5.0 to 5.6), so a degraded value in one month equals a healthy value in another.""")
    section("Scenario 4: cooling performance degradation", "08_scenario_cooling",
    """Supply and indoor temperature rise and reset after maintenance. Before E03 a set-point reduction of about 1 °C, starting 3.5 days before onset, pulls supply air down while the fault is still developing. Indoor temperature keeps rising. There are only **2 cooling faults** in training.""")
    section("Scenario 5: temporary abnormalities", "09_scenario_temporary",
    """Set-point changes and capacity dips raise supply air for days, as far as early cooling degradation does. Efficiency dips lower COP with no fault. A false precursor looks like early degradation and then recovers. Telling these apart needs duration, slope and the combination of sensors. Whether that is enough is for the models to show.""")
    section("How far cooling degradation separates from everything else", "15_cooling_overlap",
    """The ROC AUC of the 24 h mean supply temperature for "cooling fault within 14 days" is 0.827: the chance that such a row ranks above a row with no fault within 14 days. It describes rows from **2 independent events**, not 2,688 independent examples. Only 10% of those rows exceed the 99th percentile of the other rows: 29% in the last 5 days and none earlier. The 0.95 reported at the first G2 review was the same measure on version 1.""")
    section("Five scenarios side by side", "10_scenario_comparison",
    """Vibration moves most for mechanical faults, supply air for cooling and COP for heat transfer. Temporary abnormalities now overlap all of them.""")
    section("Power against load", "11_power_vs_load",
    """At the same load, heat transfer degradation draws 2 to 7% more power. Cooling degradation and temporary abnormalities draw slightly less, because lost capacity raises the load reading as well. Power per load helps with one fault type only.""")
    section("Missing values, gaps and duplicates", "12_missing_and_gaps",
    """Each sensor misses about 0.3% of cells. Four gaps remove 240 rows, the longest 2 days; these stay empty and their Fault value stays unknown. 40 duplicated timestamps were reduced to the first reading received.""")
    section("Cleaning, before and after", "13_cleaning_before_after",
    """Large jumps and impossible values are removed. A sensor is flagged as frozen at its 8th identical reading and removed from the 8th to 11th, depending on how often it repeats naturally. Suspicious but plausible readings are kept and marked in indicator columns. Short holes are carried forward for up to 1 h, then filled with the training median for that month and hour.""")

    cells += [md("## Critical checks on training data"), md("How well one signal alone separates the 14-day label (ROC AUC, 0.5 is chance):"),
        code('pd.DataFrame(checks["single_signal_auc_train"]).T.sort_values("all_faults", ascending=False).head(8)'),
        md("Best result of a single threshold rule, tuned on the same data (so optimistic):"),
        code('pd.DataFrame({(rule, budget): result for rule, both in checks["threshold_rules_train"].items() for budget, result in both.items()}).T'),
        md("Chance level: an alert every N days that ignores every sensor:"),
        code('pd.DataFrame(checks["no_skill_train"]).T'),
        md("""No single threshold rule is far above chance. Within 0.5 false alerts per month the vibration and COP rules warn 3 of 8 faults at least 7 days early, output per load 2 and supply air 1, against 1.6 expected from alerts that ignore the sensors. With 8 faults, a difference of one or two faults is not meaningful."""),
        md("Why output per load carries information at all:"),
        code('pd.Series(checks["capacity_dependency_train"])'),
        md("""In the simulator `COP x power / load` equals available capacity exactly, apart from sensor noise, because load is defined as a share of available capacity. Had load meant a share of rated capacity, the ratio would carry almost nothing (AUC 0.531 against 0.704). It stays as a baseline, and the models will be run with and without it.

There are only **8 independent fault events** to learn from. Expect overfitting risk, most for the LSTM.""")]
    write("01_data_exploration", cells)


def feature_engineering():
    cells = [md("""# 02. Feature and target engineering (milestone M4)

Code: `src/features.py` and `src/dataset.py`. Full table: `docs/feature_dictionary.md`.
Signals are explored on the **training period only**."""),
             code(SETUP + """
import joblib
from features import feature_set, prepare
from generate_data import load_config
from preprocessing import load_raw
config = load_config()
data, targets, features, dictionary, _ = prepare(load_raw(), config["splits"], joblib.load("../models/preprocessing.joblib"))"""),
             md("""## Target
`label(t) = 1` if a new fault episode starts in `(t, t + 14 days]`. Onsets come from the observed `Fault` column.
A row is **scored** unless it is in the last 14 days of its split (purge), in a fault or a gap, in the first 7 days
of the data (no history), or has an unknown outcome (a gap of 12 h or more lies ahead)."""),
             code("""pd.DataFrame({name: {"rows": len(p), "scored": int(p.scored.sum()), "positive %": round(100 * p.loc[p.scored, "label"].mean(), 1),
                     "fault onsets": int(p.onset.sum()), "unknown label": int(p.label.isna().sum())}
              for name, p in targets[targets.split != ""].groupby("split", sort=False)}).T"""),
             md("## Feature groups and ablation sets"),
             code("""display(dictionary.groupby("group").size().rename("features").to_frame().T)
{v: len(feature_set(dictionary, v)) for v in ["all", "no_ratio", "no_load"]}"""),
             md("""`no_ratio` drops delivered cooling and output per load. `no_load` also drops the load reading and everything computed
from it. A test perturbs the load reading and checks that no `no_load` feature changes.

**Still able to carry load information in `no_load`:** vibration (the simulator adds a term proportional to load) and supply
air temperature (falls as demand rises). `power x cop` can be rebuilt by a tree, but that is delivered cooling, which
reveals capacity only when divided by load."""),
             code("""pd.set_option("display.max_colwidth", 90)
dictionary[dictionary.group.isin(["physical", "residual", "sustained"])][["feature", "calculation", "meaning", "limitation"]]"""),
             md("## Selected features through three training faults"),
             code("""events = targets.index[targets.onset & (targets.split == "train")][:3]
rows = ["vibration_dev", "cop_dev_mean_24h", "supply_dev_mean_24h"]
fig, axes = plt.subplots(len(rows), 3, figsize=(13, 6.5), sharey="row")
for col, onset in enumerate(events):
    window = features.loc[onset - pd.Timedelta(days=40): onset]
    days = (window.index - onset) / pd.Timedelta(days=1)
    for ax, name in zip(axes[:, col], rows):
        ax.plot(days, window[name], color="#2a78d6", lw=0.8)
        ax.axvspan(-14, 0, color="#eb6834", alpha=0.10, lw=0)
        ax.axhline(0, color="#999999", lw=0.8)
    axes[0, col].set_title(f"onset {onset:%d %b %Y}")
    axes[-1, col].set_xlabel("days before onset")
for ax, name in zip(axes[:, 0], rows):
    ax.set_ylabel(name)
fig.suptitle("Deviations from the expected reading (shaded: the 14 days labelled 1)")
fig.tight_layout()"""),
             md("""Vibration deviation rises before the mechanical fault (E01). Efficiency deviation falls before all three faults. Before
the cooling fault (E03) the supply deviation rises and then drops in the last days, where a set-point reduction takes effect."""),
             md("## How much one feature separates the label (training rows, 0.5 is chance)"),
             code("""from sklearn.metrics import roc_auc_score
m = (targets.split == "train") & targets.scored
y = targets.loc[m, "label"].astype(int)
def auc(x):
    ok = x.notna()
    value = roc_auc_score(y[ok], x[ok])
    return max(value, 1 - value)
pd.Series({c: auc(features.loc[m, c]) for c in features}).sort_values(ascending=False).head(15).round(3).to_frame("ROC AUC")"""),
             md("""The best single feature reaches about 0.73. Change and short-versus-long features of efficiency, output per load and
vibration rank above the raw sensors. This ranking describes 8 training faults and is not a selection step: all
features go to the models.

**Limitations:** the expected-reading fits are in-sample on healthy training rows, so deviations look cleaner in training
than later. Outdoor temperature and humidity carry the season, which a model could confuse with the fault schedule.""")]
    write("02_feature_engineering", cells)


def model_training():
    cells = [md("""# 03. Model training (milestone M5)

Code: `src/train_models.py` and `src/select_thresholds.py`. This notebook reads the saved results; it does not retrain.
**Only training and validation data appear here.** Models and thresholds were frozen before the test period was scored."""),
             code(SETUP + """
frozen = json.loads((ROOT / "models/frozen.json").read_text())
info = {k: json.loads((ROOT / f"models/{k}_info.json").read_text()) for k in ["rf", "xgb", "lstm"]}
print("training rows:", {k: v["training_rows"] for k, v in info.items()}, "| validation positive share", round(frozen["validation_positive_share"], 3))"""),
             md("## Search (validation average precision)"),
             code("""for kind in ["rf", "xgb", "lstm"]:
    print(kind)
    display(pd.read_csv(ROOT / f"outputs/metrics/search_{kind}.csv").sort_values("validation_average_precision", ascending=False).round(3))"""),
             md("""The settings of one family differ by a few hundredths of average precision, which 3 validation faults cannot
resolve. LSTM sequences overlap heavily: 7,000 training sequences are far from 7,000 independent examples.
XGBoost early stopping sometimes keeps only a few trees (`best_iteration`), a sign that the validation curve is erratic."""),
             md("## LSTM training curves"),
             code("""h = info["lstm"]["variants"]["all"]["history"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, key in zip(axes, ["loss", "pr_auc"]):
    ax.plot(range(1, len(h[key]) + 1), h[key], marker="o", color="#257de0", label="training")
    ax.plot(range(1, len(h[key]) + 1), h["val_" + key], marker="o", color="#f47230", label="validation")
    ax.set_title(key)
    ax.set_xlabel("epoch")
axes[0].legend()
fig.tight_layout()"""),
             md("""Training fit keeps improving while validation does not: the LSTM starts to memorise within a few epochs.
Early stopping keeps the best validation epoch."""),
             md("## Frozen operating points (validation)"),
             code("""rows = []
for name, entry in frozen["approaches"].items():
    for budget, p in entry["budgets"].items():
        e = p["validation_events"]
        rows.append({"approach": name, "budget": budget, "AP": round(entry["average_precision"], 3), "threshold": round(p["threshold"], 3),
                     "k": p["k"], "early": e["early"], "detected": e["detected"], "false alerts/month": round(e["false_alerts_per_month"], 2),
                     "time in alert": f"{e['share_of_time_in_alert']:.0%}"})
pd.DataFrame(rows)"""),
             md("""The budget of 0.5 per month allows one false alert in the validation period, so selection is coarse.
At 1 per month some thresholds are so low that an alert is open most of the time; such results are not useful
in practice. Validation is used for early stopping, settings and thresholds, so all of these numbers are optimistic."""),
             md("## Risk score on the validation period"),
             code("""v = pd.read_csv(ROOT / "outputs/predictions/validation_scores.csv", parse_dates=["Timestamp"], index_col="Timestamp")
fig, axes = plt.subplots(3, 1, figsize=(13, 6.5), sharex=True)
for ax, (kind, name, tint) in zip(axes, [("rf", "Random Forest", "#257de0"), ("xgb", "XGBoost", "#f47230"), ("lstm", "LSTM", "#00b894")]):
    ax.plot(v.index, v[f"{kind}|all"], color=tint, lw=0.8)
    ax.fill_between(v.index, 0, 1, where=v["label"] == 1, color="#f2a600", alpha=0.15, lw=0)
    ax.axhline(frozen["approaches"][f"{kind}|all"]["budgets"]["0.5"]["threshold"], color="#333333", ls=":", lw=1)
    ax.set_title(name, loc="left")
    ax.set_ylim(0, 1)
fig.suptitle("Validation risk scores (shaded: fault within 14 days; dotted: threshold at budget 0.5)")
fig.tight_layout()""")]
    write("03_model_training", cells)


def evaluation():
    cells = [md("""# 04. Evaluation and interpretability (milestones M6 and M7)

This notebook reads saved results; it does not retrain or rescore. The test period was scored once, after the models,
thresholds and alert rules were frozen. All data is synthetic. Full report: `docs/model_comparison.md`."""),
             code(SETUP + """
results = pd.read_csv(ROOT / "outputs/metrics/test_results.csv")
per_fault = pd.read_csv(ROOT / "outputs/metrics/test_per_fault.csv")
def figure(name):
    display(Image(filename=str(ROOT / "outputs/figures" / f"{name}.png")))
columns = ["approach", "budget", "average_precision", "precision", "recall", "f1", "detected", "early", "late", "missed",
           "mean_lead_days", "false_alerts_per_month", "share_of_time_in_alert"]
main = results[results.approach.isin(["rf|all", "xgb|all", "lstm|all"]) | (results.variant == "baseline")]
pd.set_option("display.width", 200)"""),
             md("## Models and simple rules on the test period"),
             code("main[columns].round(3)"),
             code('figure("16_test_comparison")'),
             md("""No model beats the vibration rule on early warnings at the 0.5 budget, and all three models exceed that
false alert budget on test. At the budget of 1 per month the tree models keep an alert open most of the time.
There are only 3 test faults, so one fault is 33 percentage points."""),
             md("## Timestamp-level view"),
             code('figure("17_test_precision_recall")'),
             code('figure("18_test_confusion")'),
             md("""Average precision is 0.53 to 0.64 against a no-skill level of 0.46. On validation it was about 0.82."""),
             md("## Alerts over time and lead time per fault"),
             code('figure("19_test_risk_timeline")'),
             code('figure("20_test_lead_times")'),
             code('per_fault[(per_fault.budget == 0.5) & per_fault.approach.isin(["rf|all", "xgb|all", "lstm|all"])]'),
             md("## Ablation"),
             code('figure("21_ablation")'),
             md("""Removing the capacity ratios or everything derived from load does not consistently hurt, so the results
do not visibly depend on the simulator identity `COP x power / load = available capacity`."""),
             md("## What the models used"),
             code('figure("22_rf_importance")'),
             code('figure("23_xgb_shap_summary")'),
             code('figure("24_xgb_shap_one")'),
             md("""Impurity importance, permutation importance and SHAP rank features differently, because the features are
strongly correlated. All three describe the model's behaviour on this data; none shows that a signal causes a fault."""),
             md("## LSTM training and calibration"),
             code('figure("25_lstm_loss")'),
             code('figure("26_calibration")'),
             md("""The Brier scores are worse than for a constant guess: the scores are not calibrated probabilities."""),
             md("## Why test differs from validation"),
             code("""for name in ["signal_separation", "score_by_split", "test_alert_context_base_rate"]:
    display(pd.read_csv(ROOT / f"outputs/metrics/{name}.csv").round(3))
context = pd.read_csv(ROOT / "outputs/metrics/test_alert_context.csv")
context[(context.budget == 0.5) & (context.outcome == "false")]"""),
             md("""The single signals separate the label less on test, most clearly efficiency and vibration. Most false
alerts followed a simulated fault-like disturbance, but such disturbances are common (see the base rate), so this does
not show that they caused the alerts.""")]
    if (ROOT / "outputs/metrics/stress_results.csv").exists():
        cells += [md("""## Seed-100 robustness check (milestone M7)
A new 90-day synthetic period from a configuration frozen before modelling, with the same frozen pipeline."""),
                  code("""stress = pd.read_csv(ROOT / "outputs/metrics/stress_results.csv")
stress[stress.approach.isin(["rf|all", "xgb|all", "lstm|all"]) | (stress.variant == "baseline")][columns].round(3)"""),
                  code('figure("27_stress_comparison")'),
                  code('figure("28_stress_risk_timeline")'),
                  code('figure("29_stress_lead_times")'),
                  md((ROOT / "docs/robustness_notes.md").read_text(encoding="utf-8"))]
    write("04_model_evaluation", cells)


NOTEBOOKS = {"01": exploration, "02": feature_engineering, "03": model_training, "04": evaluation}

if __name__ == "__main__":
    for key in sys.argv[1:] or sorted(NOTEBOOKS):
        NOTEBOOKS[key]()
