"""Score the ORIGINAL frozen approaches (models/*.joblib|json|keras, models/preprocessing.joblib, thresholds in models/frozen.json) on fleet chillers.
Nothing from the original project is modified or refit: the original cleaning calibration, feature reference, models and thresholds are applied as frozen.
Labels, scored rows and event definitions are the Phase-2 ones (identical to the original definition for h=14; tests/test_phase2_leakage.py)."""
import json
from pathlib import Path
import numpy as np
import modeling, preprocessing
from features import build_features
from phase2 import fleetio as fio

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("rf", "xgb", "lstm")

def original_candidates(set_name, variant, chillers, items):
    frozen = json.loads((ROOT / "models" / "frozen.json").read_text()); pp = modeling.frozen_preprocessing()
    dirs = {d.name: d for d in fio.chiller_dirs(set_name, variant)}
    loaded = {k: modeling.load_model(k, "all") for k in KINDS}
    scores = {k: {} for k in KINDS}
    for it in items:
        cid = it["cid"]; raw = fio.load_raw(dirs[cid])
        data, _, _ = preprocessing.clean(raw, pp["cleaning"])
        feats, dic = build_features(data, pp["features"]); rows = modeling.available(data)
        assert len(data) == len(chillers[cid]["data"]), "grid mismatch between original and Phase-2 cleaning"
        for k in KINDS:
            cols = frozen["approaches"][f"{k}|all"]["features"]
            s = modeling.predict(k, loaded[k], cols, feats, rows).astype("float32")
            scores[k][cid] = s[it["start_pos"]:]
    cands = []
    for k in KINDS:
        ap = frozen["approaches"][f"{k}|all"]
        alert = {b: {"smoothing": "none", "threshold": float(v["threshold"]), "k": int(v["k"]), "close_h": int(frozen["alert_rules"]["close_after_h"])} for b, v in ap["budgets"].items()}
        cands.append({"name": f"original_{k}_h14", "kind": "external", "h": 14, "alert": alert, "calibrator": None,
                      "prevalence": float(frozen["validation_positive_share"]), "_scores": [scores[k][it["cid"]] for it in items]})
    return cands
