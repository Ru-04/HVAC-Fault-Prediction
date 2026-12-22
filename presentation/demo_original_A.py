"""Read-only demo of the frozen Original A forest on two NON-sealed fleets (pilot = regular schedule, irregular_dev = irregular schedule).

    .venv\\Scripts\\python.exe -B presentation\\demo_original_A.py            scores the fleets with the frozen forest (inference only)
    .venv\\Scripts\\python.exe -B presentation\\demo_original_A.py --saved    re-uses the frozen forest's scores saved by the rehearsal run (faster)
    .venv\\Scripts\\python.exe -B presentation\\demo_original_A.py --final    only prints the saved final-test result tables (reads two small result files; no data, no model)

Nothing is fitted, tuned or written. The forest is loaded only if its SHA-256 matches phase3/outputs_submission/frozen_candidate_manifest.json.
It reuses the project's own scoring and metric code (phase3/src/submission/frozen_scoring.py, phase3/src/v5/evaluate_core.py).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase3" / "src" / "submission"))
sys.path.insert(0, str(ROOT / "phase3" / "src" / "v5"))

import joblib
import numpy as np
import pandas as pd

import frozen_scoring as FS
import evaluate_core as EC

SETS = {"pilot": "regular schedule", "irregular_dev": "irregular schedule"}
VARIANT = "A"


def show_final():
    base = ROOT / "phase3" / "outputs_submission" / "sealed"
    res = pd.read_csv(base / "report" / f"results_{VARIANT}.csv").set_index("group")
    lead = pd.read_csv(base / f"lead_times_{VARIANT}.csv").set_index("group")
    out = pd.DataFrame({"chillers": res.chillers, "faults": res.fault_events, "accuracy": res.accuracy, "precision": res.precision, "recall": res.recall, "F1": res.f1,
                        "detection": res.fault_detection, "mean lead (days)": lead.lead_mean_days, "warned 7+ d": res.early_warning_ge7d,
                        "false alerts/chiller-month": res.false_alerts_per_chiller_month})
    print("Original A, frozen model and alert rule, scored once on the sealed final-test fleets (saved results, written 2026-12-22)")
    print(out.round(3).to_string())


def main():
    if "--final" in sys.argv:
        return show_final()
    t0 = time.time()
    FS.verify_frozen(VARIANT)
    print("frozen files match the manifest (SHA-256): model, alert rule, configuration")
    rule = FS.frozen_rule(VARIANT)
    print("alert rule:", rule)
    if "--saved" in sys.argv:
        scored = joblib.load(ROOT / "phase3" / "outputs_submission" / "rehearsal" / f"scored_{VARIANT}.joblib")
        print("scores: saved by the rehearsal run with the same frozen forest")
    else:
        scored = FS.score_sets(VARIANT, tuple(SETS), SETS)
        print("scores: computed now by the frozen forest (inference only)")
    print(f"{len(scored)} chillers, {sum(len(c['score']) for c in scored):,} timestamps, {time.time() - t0:.0f} s\n")

    events_dir_of = lambda st: ROOT / "data" / "fleet_v3" / st / f"variant_{VARIANT}"
    win, alr, evs, _ = EC.fleet_rows({"x": scored}, {"x": {rule["expiry_days"]: rule}}, {"x": "Original A"}, "non-sealed demo", "frozen rule", events_dir_of, expiries=(rule["expiry_days"],))
    ev = pd.DataFrame(evs)
    rows = {}
    for w, a in zip(win, alr):
        g = a["group"]
        lead = ev if g == "all" else ev[ev.group == g]
        rows[g] = {"accuracy": w["accuracy"], "precision": w["precision"], "recall": w["recall"], "F1": w["f1"],
                   "faults": a["fault_events"], "detected": a["events_detected"], "detection": a["fault_detection"],
                   "mean lead (days)": lead.lead_days.dropna().mean(), "warned 7+ d": a["early_warning_ge7d"],
                   "false alerts/chiller-month": a["false_alerts_per_chiller_month"]}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\nrow metrics: one 15-minute row, positive = a new fault starts within 14 days, alert = score at or above the threshold")
    print("alert metrics: detection = alert within 14 days before the fault; warned 7+ d = that alert started 7 or more days before it")


if __name__ == "__main__":
    main()
