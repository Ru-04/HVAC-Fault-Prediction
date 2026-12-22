"""Write phase3/notebooks/final_random_forest.ipynb (no outputs). Execute it with
   .venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace phase3/notebooks/final_random_forest.ipynb
It loads the development fleets, builds the features, fits the final Random Forest, evaluates it and writes predictions.
Everything heavy is cached (phase3/outputs/cache) after the first run."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# HVAC chiller fault prediction: final Random Forest

Predicts, for every 15-minute reading of a chiller, whether a fault will start within the next **14 days**, and raises an alert when the score stays high.
All data are synthetic. This notebook uses the development fleets and the non-sealed confirmation fleets only; the two sealed final-test fleets are never opened here.

What it does, in order: (1) loads the data and the frozen settings, (2) explains the features, (3) shows what the sensors do before faults,
(4) fits the final Random Forest on all 24 development chillers, (5) compares it with the original Random Forest on the development folds,
(6) writes predictions for the confirmation fleets and checks the file."""),
    code("""import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path.cwd()
while not (ROOT / "phase3").exists():
    ROOT = ROOT.parent
sys.path[:0] = [str(ROOT / "phase3" / "src"), str(ROOT / "src")]
import p3common as C, p3run, final_rf
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
VARIANT = "A"          # data variant A (variant B differs only in how load is generated; results are in the report)
print("project root:", ROOT)"""),
    md("## 1. Data and frozen settings\nThe development data are 24 chillers (546 days of 15-minute readings each). Faults are labelled as the observed `Fault` flag. Sensors present: outdoor/indoor temperature, humidity, load, supply/return air temperature, power, COP and vibration (no pressure, flow or current)."),
    code("""dev = C.fleet.load_set("development", VARIANT, "P0")
rows = [{"chiller": c, "readings": len(ch["data"]), "faults": len(ch["events"]), "fault_types": ", ".join(sorted(ch["events"].type.unique()))} for c, ch in sorted(dev.items())]
print(pd.DataFrame(rows).head(6).to_string(index=False)); print("...", len(dev), "chillers,", sum(r["faults"] for r in rows), "labelled faults")
print(json.dumps(json.loads((ROOT / "phase3" / "models" / "final_config.json").read_text()), indent=2))
print("frozen Random Forest settings:", C.SELECTION[VARIANT]["best"]["rf"])"""),
    md("""## 2. Features (all use only readings at or before the prediction time)
* **Phase 2 historical set (53 columns):** current readings, 1 h / 6 h / 1 d lags, 24 h and 7 d means and spreads, 3 d and 7 d changes and slopes, short-minus-long differences, shares of abnormal readings. Deviations are measured against the chiller's own first 30 healthy days after removing what load and weather explain.
* **Degradation set (`d_`, 39 columns, added in Phase 3; 92 columns in total with the set above):** the same signals measured against the chiller's own *recent* healthy behaviour (the 24 days that ended 21 days earlier, past faults and recoveries left out), then accumulated: CUSUM of deviations, hours continuously above 2 spreads, share of the last 7 days above 1.5 spreads, raised floor, short-versus-long moving averages, acceleration, and how many signals agree.
* **Tried and rejected (`l_`, 14/30-day windows, supply-return dT, percentage changes):** see the experiment table in the report; they did not improve ranking and lengthened alert time."""),
    code("""k, fold = next(p3run.folds_with_extras(VARIANT))
groups = p3run.feature_groups(fold)
print({name: len(cols) for name, cols in groups.items() if name in ("base", "degradation", "long")})
print("example degradation features:", groups["degradation"][:8])"""),
    md("## 3. What the sensors do before a fault\nAUC of each signal separating the days before a fault from healthy days (0.5 = no information). Precursors appear mostly in the last 7 days; vibration (mechanical faults) and indoor temperature (cooling faults) start 14 to 21 days ahead."),
    code("""display(Image(str(ROOT / "phase3" / "outputs" / "report" / "figures" / "12_fault_patterns.png")))"""),
    md("## 4. Fit the final Random Forest and predict\nFits on all 24 development chillers with the frozen settings and scores the confirmation fleets with the alert rule chosen on the development out-of-fold scores at 0.5 false alerts per chiller-month. The alert opens after consecutive high readings, closes after hours below, and **expires after 7 days** (a still-high score notifies again)."),
    code("""pred = final_rf.fit_predict(VARIANT, ("pilot", "irregular_dev"))
print(pred.groupby("set").agg(rows=("score", "size"), scored=("scored", "sum"), alerts=("new_alert", "sum")))
pred.head()"""),
    md("## 5. Evaluation on the development folds (24 chillers, 4 folds, 14-day purge; alert settings chosen on three folds and applied to the fourth)"),
    code("""t = pd.read_csv(ROOT / "phase3" / "outputs" / "p20" / f"results_{VARIANT}.csv")
t = t[(t.budget == .5)].drop_duplicates("name", keep="last").set_index("name")
cols = ["ap", "auc_pooled", "detected_share", "early7_share", "median_lead_days", "alert_precision", "fa_per_chiller_month", "time_in_alert"]
print(t.loc[["control__rf", "plus_degradation__rf"], cols].rename(index={"control__rf": "original Random Forest", "plus_degradation__rf": "final Random Forest"}).round(3).to_string())"""),
    code("""final = pd.read_csv(ROOT / "phase3" / "outputs" / "report" / "final_comparison.csv")
final.set_index(["variant", "system"]).T.round(3)"""),
    code("""pd.read_csv(ROOT / "phase3" / "outputs" / "report" / "final_expiry.csv").round(3)"""),
    md("### Effect of the 7-day alert expiry (five seeds, same nested protocol)\nThe expiry rule changes only the alerts, not the scores. `early7_share` is the share of faults warned at least 7 days ahead."),
    code("""s = pd.read_csv(ROOT / "phase3" / "outputs" / "p16" / f"seeds_{VARIANT}.csv")
s.groupby(["system", "rule"])[["early7_share", "detected_share", "alert_precision", "fa_per_chiller_month", "time_in_alert"]].agg(["mean", "std"]).round(3)"""),
    md("### Why early warning is limited\nEvent-aligned precursor analysis (see `phase3/docs/early_warning_diagnosis.md`): share of faults showing a change beyond healthy noise N days before onset."),
    code("""r = pd.read_csv(ROOT / "phase3" / "outputs" / "precursors" / f"at_lead_rates_{VARIANT}.csv")
r.pivot_table(index="type", columns="lead_days", values="share_with_signature")[[30, 21, 14, 10, 7, 3]].round(2)"""),
    md("## 6. Prediction file checks"),
    code("""checks = {}
for st, g in pred.groupby("set"):
    for cid, x in g.groupby("chiller", sort=False):
        assert x.timestamp.is_monotonic_increasing and not x.timestamp.duplicated().any(), (st, cid)
        assert x.score.dropna().between(0, 1).all()
        assert set(x.alert_open.unique()) <= {0, 1} and set(x.new_alert.unique()) <= {0, 1}
        assert (x.loc[x.scored == 1, "score"].notna()).all()
print("ordering, ranges and flags OK;", len(pred), "rows;", int(pred.score.isna().sum()), "unscored rows (commissioning period or gaps) have an empty score")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = ROOT / "phase3" / "notebooks"; out.mkdir(exist_ok=True)
nbf.write(nb, out / "final_random_forest.ipynb")
print("written", out / "final_random_forest.ipynb")
