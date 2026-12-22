"""Score fleets with the FROZEN Original forest and its frozen alert rule. Inference only: no fitting, no threshold search, no file under phase3/models is written.

Used twice, with the same code:
  * original_report.py   on the seven confirmation fleets (looked at in Phase 2, so not untouched), and
  * sealed_final_eval.py on the two sealed final-test fleets, only after the owner's written approval.

The forest is loaded only if its SHA-256 equals the one in phase3/outputs_submission/frozen_candidate_manifest.json.
Reference values for the features (each chiller's own recent normal) come from the 24 development chillers, exactly as in phase3/src/final_rf.py.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for sub in ("src", "experiments/evaluation", "experiments/training", "phase3/src"):
    sys.path.insert(0, str(ROOT / sub))

import joblib
import numpy as np

import p3common as C
import p3features
import p3long
from phase2 import alerts

MODELS = ROOT / "phase3" / "models"
MANIFEST = ROOT / "phase3" / "outputs_submission" / "frozen_candidate_manifest.json"
CONFIRMATION_GROUP = {"pilot": "regular schedule", "rep1": "regular schedule", "rep2": "regular schedule", "rep3": "regular schedule",
                      "stress": "stress", "memoryless": "memoryless schedule", "irregular_dev": "irregular schedule"}


def verify_frozen(variant):
    """Stop unless the forest, the alert rule and the configuration are byte-identical to the manifest."""
    saved = json.loads(MANIFEST.read_text())["files"]
    for name in (f"final_rf_{variant}.joblib", f"final_alert_rule_{variant}.json", "final_config.json"):
        rel = f"phase3/models/{name}"
        if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != saved[rel]:
            raise SystemExit(f"{rel} differs from the frozen manifest: refusing to score")


def frozen_rule(variant):
    rule = json.loads((MODELS / f"final_alert_rule_{variant}.json").read_text())
    return {k: rule[k] for k in ("smoothing", "threshold", "consecutive_rows", "close_hours", "expiry_days")}


def score_sets(variant, sets, group_of):
    """Containers (one per chiller) with the frozen forest's score, label, fault flag and onsets, for the chillers of `sets`."""
    verify_frozen(variant)
    dev = C.fleet.load_set("development", variant, "P0")
    test, where = {}, {}
    for st in sets:
        for cid, chiller in C.fleet.load_set(st, variant, "P0").items():
            test[f"{st}:{cid}"], where[f"{st}:{cid}"] = chiller, st
    extra = dict(p3long.extras_all("development", variant, dev))
    for st in sets:
        for cid, X in p3long.extras_all(st, variant, C.fleet.load_set(st, variant, "P0")).items():
            extra[f"{st}:{cid}"] = X
    fold = p3features.augment(C.fleet.build_final(dev, test), extra)
    saved = joblib.load(MODELS / f"final_rf_{variant}.joblib")
    scores = saved["model"].predict_items(fold["val"])
    out = []
    for item, s in zip(fold["val"], scores):
        off, st = item["offset"], where[item["cid"]]
        out.append({"set": st, "group": group_of[st], "chiller": item["cid"].split(":", 1)[1], "timestamps": item["X"].index[off:], "score": np.asarray(s, float),
                    "label": np.nan_to_num(item["label"][14][off:]), "scored": np.asarray(item["scored"][14][off:], bool),
                    "fault": np.asarray(item["fault_seg"], int)[:len(item["X"]) - off], "onsets": item["onsets"][14]})
    return out
