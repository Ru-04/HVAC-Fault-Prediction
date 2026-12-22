"""V5 evaluation from saved scores: development out-of-fold (nested thresholds), validation fleet, holdout fleets.

Everything is computed from scores and labels already on disk. Alert settings are always chosen on development-side data (out-of-fold scores of the
other folds, or the validation fleet), never on the fleet being reported.

    python phase3/src/v5/evaluate_v5.py dev A|B
    python phase3/src/v5/evaluate_v5.py fleets validation|holdout A|B      (the holdout needs outputs_v5/frozen/frozen_config.json)
Output: phase3/outputs_v5/metrics/{window,alert,events,per_chiller}_<split>_<variant>.csv
"""
import json
import sys

import v5env
from v5env import C, V5_OUT, V5_DATA
import joblib
import pandas as pd

import evaluate_core as EC

OUT = V5_OUT / "metrics"
SYSTEM_LABEL = {"control__rf": "control (original RF, 53 features)", "plus_degradation__rf": "final design (RF + 39 degradation features)",
                "plus_v5__rf": "V5 candidate (RF + 39 + 6 v_ features)"}
EXPIRIES, BUDGET, SYSTEMS = EC.EXPIRIES, EC.BUDGET, EC.SYSTEMS
operating_point, dev_scores, unit_of = EC.operating_point, EC.dev_scores, EC.unit_of


def write(tag, variant, win, alr, evs, per_chiller=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("window", win), ("alert", alr), ("events", evs), ("per_chiller", per_chiller)):
        if rows:
            pd.DataFrame(rows).assign(variant=variant).to_csv(OUT / f"{name}_{tag}_{variant}.csv", index=False)
    print(tag, variant, "windows", len(win), "alert rows", len(alr), "events", len(evs), flush=True)


def main(argv):
    if argv[0] == "dev":
        variant = v5env.variant_arg(argv[1])
        write("dev", variant, *EC.dev_nested(variant, V5_DATA / "development" / f"variant_{variant}", SYSTEM_LABEL))
        return
    stage, variant = argv[1], v5env.variant_arg(argv[2])
    if stage not in ("validation", "holdout"):
        raise SystemExit(f"stage must be validation or holdout, not {stage!r}")
    scored = joblib.load(V5_OUT / "scores" / f"{stage}_{variant}.joblib")
    events_dir_of = lambda st: V5_DATA / st / f"variant_{variant}"
    if stage == "validation":
        # the operating point is selected on this very fleet, so the numbers are a fit, not an independent test
        ops = {s: {e: EC.operating_point([EC.unit_of(c) for c in items], e) for e in EXPIRIES} for s, items in scored.items()}
        (V5_OUT / "frozen").mkdir(parents=True, exist_ok=True)
        (V5_OUT / "frozen" / f"operating_points_validation_{variant}.json").write_text(json.dumps(ops, indent=1))
        write("validation", variant, *EC.fleet_rows(scored, ops, SYSTEM_LABEL, "validation fleet (threshold fitted here)", "validation", events_dir_of))
        return
    frozen = json.loads((V5_OUT / "frozen" / "frozen_config.json").read_text())
    for source in ("validation", "development_oof"):
        ops = {s: {int(expiry): op for expiry, op in d.items()} for s, d in frozen["operating_points"][variant][source].items()}
        write(f"holdout_{source}", variant, *EC.fleet_rows(scored, ops, SYSTEM_LABEL, "holdout (untouched)", source, events_dir_of))


if __name__ == "__main__":
    main(sys.argv[1:])
