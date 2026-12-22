"""Freeze the V5 decisions before the holdout is scored.

    python phase3/src/v5/freeze.py          needs: development and validation evaluations of both variants, forests from the validation stage

Decision rule, fixed before any V5 result was read (also written into the registry entry):
  The 6 extra v_ features are adopted only if, in BOTH variants, on development out-of-fold results with the 7-day alert rule,
    pooled-fold average precision is at least .005 higher than the 39-feature forest,
    early warning (7+ days) is no more than .01 lower, and fault detection no more than .02 lower.
  Otherwise the 39-feature forest (the submitted design, refitted on V5 data) is the V5 model.
Alert settings: chosen on the validation fleet (forest fitted on development only) for the V5 protocol, and, for comparability with the Original and V4
protocol, on the development out-of-fold scores. Holdout fleets influence neither.
"""
import hashlib
import json
import time

import v5env
from v5env import C, V5_OUT
import joblib
import pandas as pd

import evaluate_v5 as E
from fit_score import FREEZE_FILE, MODEL_DIR
from run_dev import SYSTEMS

RULE = {"ap_gain_min": .005, "early7_loss_max": .01, "detection_loss_max": .02}
CANDIDATE, REFERENCE = "plus_v5__rf", "plus_degradation__rf"


def dev_numbers(variant):
    window = pd.read_csv(V5_OUT / "metrics" / f"window_dev_{variant}.csv")
    alert = pd.read_csv(V5_OUT / "metrics" / f"alert_dev_{variant}.csv")
    out = {}
    for system in (REFERENCE, CANDIDATE):
        label = E.SYSTEM_LABEL[system]
        w = window[(window.system == label) & (window.group == "all") & (window.alert_expiry_days == 7) & window.threshold_kind.str.startswith("alert")].iloc[0]
        a = alert[(alert.system == label) & (alert.group == "all") & (alert.alert_expiry_days == 7)].iloc[0]
        out[system] = {"ap_fold_mean": float(w.average_precision_fold_mean), "early7": float(a.early_warning_ge7d), "detection": float(a.fault_detection)}
    return out


def adopt_v5_features(numbers):
    verdicts = {}
    for variant, n in numbers.items():
        ref, cand = n[REFERENCE], n[CANDIDATE]
        verdicts[variant] = {"ap_gain": cand["ap_fold_mean"] - ref["ap_fold_mean"], "early7_change": cand["early7"] - ref["early7"], "detection_change": cand["detection"] - ref["detection"]}
        verdicts[variant]["passes"] = (verdicts[variant]["ap_gain"] >= RULE["ap_gain_min"] and verdicts[variant]["early7_change"] >= -RULE["early7_loss_max"]
                                       and verdicts[variant]["detection_change"] >= -RULE["detection_loss_max"])
    return all(v["passes"] for v in verdicts.values()), verdicts


def main():
    if FREEZE_FILE.exists():
        raise SystemExit(f"{FREEZE_FILE} already exists; a freeze is not redone")
    numbers = {v: dev_numbers(v) for v in ("A", "B")}
    adopted, verdicts = adopt_v5_features(numbers)
    chosen = CANDIDATE if adopted else REFERENCE
    operating_points, sha = {}, {}
    for variant in ("A", "B"):
        from_validation = json.loads((V5_OUT / "frozen" / f"operating_points_validation_{variant}.json").read_text())
        from_oof = {}
        for system in SYSTEMS:
            us = C.units(variant, E.dev_scores(variant, system))
            from_oof[system] = {str(e): E.operating_point(us, e) for e in E.EXPIRIES}
        operating_points[variant] = {"validation": from_validation, "development_oof": from_oof}
        for system in SYSTEMS:
            sha[f"{system}_{variant}"] = hashlib.sha256((MODEL_DIR / f"{system}_{variant}.joblib").read_bytes()).hexdigest()
    frozen = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "decision_rule": RULE, "development_numbers": numbers, "rule_verdicts": verdicts,
              "v5_features_adopted": adopted, "v5_model": chosen, "model_sha256": sha, "operating_points": operating_points,
              "generator_sha256": json.loads((v5env.V5_DATA / "generation_spec.json").read_text())["generator_sha256"],
              "false_alert_budget_per_chiller_month": E.BUDGET}
    FREEZE_FILE.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_FILE.write_text(json.dumps(frozen, indent=1))
    print("frozen: V5 model =", chosen, "| rule verdicts:", json.dumps(verdicts))


if __name__ == "__main__":
    main()
