"""The submitted model on V5 data: the frozen Original forest (fitted on the Original development chillers) and its frozen alert rule, applied unchanged to the
20 V5 holdout chillers. Same population as the V5 holdout results, so the two can be compared chiller by chiller.

    python phase3/src/v5/cross_original.py A|B     ->  phase3/outputs_v5/metrics/{window,alert,events,per_chiller}_holdout_original_model_<variant>.csv

Run only after the freeze: it reads the V5 holdout labels exactly like fit_score.py holdout does, and decides nothing.
"""
import json
import sys

import v5env
from v5env import C, V5_DATA, V5_OUT, ROOT
import joblib
import pandas as pd

import evaluate_core as EC
import features_v5
import p3features
import p3long
from fit_score import FREEZE_FILE, STAGE_SETS, container
from phase2 import fleet, fleetio

ORIGINAL_MODELS = ROOT / "phase3" / "models"
LABEL = {"original_model": "submitted model (original forest + 39 features, trained on Original data)"}


def main(variant):
    if not FREEZE_FILE.exists():
        sys.exit("run after the freeze")
    sets = STAGE_SETS["holdout"]
    # Original development chillers, with the Original paths and caches ...
    fleetio.FLEET, fleet.CACHE, C.OUT = ROOT / "data" / "fleet_v3", ROOT / "outputs" / "exp" / "cache", ROOT / "phase3" / "outputs"
    dev = C.fleet.load_set("development", variant, "P0")
    extra = dict(p3long.extras_all("development", variant, dev))
    # ... and the V5 holdout chillers with the V5 paths
    fleetio.FLEET, fleet.CACHE, C.OUT = V5_DATA, V5_OUT / "cache_phase2", V5_OUT
    test, where = {}, {}
    for st in sets:
        chillers = C.fleet.load_set(st, variant, "P0")
        for cid, chiller in chillers.items():
            test[f"{st}:{cid}"], where[f"{st}:{cid}"] = chiller, st
        for cid, X in p3long.extras_all(st, variant, chillers).items():
            extra[f"{st}:{cid}"] = X
    fold = p3features.augment(C.fleet.build_final(dev, test), extra)
    saved = joblib.load(ORIGINAL_MODELS / f"final_rf_{variant}.joblib")
    scores = saved["model"].predict_items(fold["val"])
    scored = {"original_model": [container(item, s, where[item["cid"]]) for item, s in zip(fold["val"], scores)]}
    rule = json.loads((ORIGINAL_MODELS / f"final_alert_rule_{variant}.json").read_text())
    op = {k: rule[k] for k in ("smoothing", "threshold", "consecutive_rows", "close_hours", "expiry_days")}
    events_dir_of = lambda st: V5_DATA / st / f"variant_{variant}"
    win, alr, evs, per_chiller = EC.fleet_rows(scored, {"original_model": {7: op}}, LABEL, "holdout (untouched)", "Original development data, frozen rule", events_dir_of, expiries=(7,))
    for name, rows in (("window", win), ("alert", alr), ("events", evs), ("per_chiller", per_chiller)):
        pd.DataFrame(rows).assign(variant=variant).to_csv(V5_OUT / "metrics" / f"{name}_holdout_original_model_{variant}.csv", index=False)
    print(variant, "submitted model scored on the V5 holdout:", {k: round(v, 3) for k, v in alr[0].items() if k in ("fault_detection", "early_warning_ge7d", "alert_precision", "false_alerts_per_chiller_month")}, flush=True)


if __name__ == "__main__":
    main(v5env.variant_arg(sys.argv[1]))
