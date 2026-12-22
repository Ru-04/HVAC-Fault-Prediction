"""Fit the frozen forests on all 24 V5 development chillers and score whole fleets.

    python phase3/src/v5/fit_score.py validation A|B   fit, save the forests, score the 12 validation chillers
    python phase3/src/v5/fit_score.py holdout A|B      score the 20 holdout chillers with the saved forests; refuses to run before the freeze

The forests are fitted once, on development chillers only, in the validation stage. The holdout stage loads them (hash-checked against the
freeze file) and only scores. No threshold or feature decision is made here.
"""
import hashlib
import json
import sys

import v5env
from v5env import C, V5_OUT
import joblib
import numpy as np

import features_v5
import p3features
import p3run
from phase2 import models
from run_dev import SYSTEMS

STAGE_SETS = {"validation": ("validation",), "holdout": ("holdout_regular", "holdout_irregular")}
GROUP = {"validation": "regular schedule", "holdout_regular": "regular schedule", "holdout_irregular": "irregular schedule"}
FREEZE_FILE = V5_OUT / "frozen" / "frozen_config.json"
MODEL_DIR = V5_OUT / "models"


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_items(variant, sets):
    """Fold-like structure: reference parameters from all development chillers, evaluation items for the chillers of `sets`."""
    dev = C.fleet.load_set("development", variant, "P0")
    test, where = {}, {}
    for st in sets:
        for cid, chiller in C.fleet.load_set(st, variant, "P0").items():
            test[f"{st}:{cid}"] = chiller
            where[f"{st}:{cid}"] = st
    fold = C.fleet.build_final(dev, test)
    extra = dict(features_v5.extras_v5("development", variant, dev))
    for st in sets:
        for cid, X in features_v5.extras_v5(st, variant, C.fleet.load_set(st, variant, "P0")).items():
            extra[f"{st}:{cid}"] = X
    return p3features.augment(fold, extra), where


def container(item, score, st):
    offset = item["offset"]
    return {"set": st, "group": GROUP[st], "chiller": item["cid"].split(":", 1)[1], "timestamps": item["X"].index[offset:],
            "score": np.asarray(score, float), "label": np.nan_to_num(item["label"][14][offset:]), "scored": np.asarray(item["scored"][14][offset:], bool),
            "fault": np.asarray(item["fault_seg"], int)[:len(item["X"]) - offset], "onsets": item["onsets"][14]}


def fit_models(variant, fold):
    groups = p3run.feature_groups(fold)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for name, feature_groups in SYSTEMS.items():
        cols = list(dict.fromkeys(c for g in feature_groups for c in groups[g]))
        model, _ = models.fit_model("rf", C.SELECTION[variant]["best"]["rf"], fold, cols, h=14, seed=42, n_jobs=4)
        path = MODEL_DIR / f"{name}_{variant}.joblib"
        joblib.dump({"model": model, "columns": cols, "system": name, "variant": variant}, path, compress=3)
        fitted[name] = (model, cols)
        print(variant, "fitted", name, len(cols), "features", flush=True)
    return fitted


def load_models(variant):
    """Forests from the validation stage, accepted only if their hashes match the freeze file."""
    frozen = json.loads(FREEZE_FILE.read_text())
    out = {}
    for name in SYSTEMS:
        path = MODEL_DIR / f"{name}_{variant}.joblib"
        if file_sha256(path) != frozen["model_sha256"][f"{name}_{variant}"]:
            sys.exit(f"{path.name} does not match the freeze file; refusing to score the holdout")
        out[name] = joblib.load(path)["model"]
    return out


def main(stage, variant):
    sets = STAGE_SETS[stage]
    if stage == "holdout" and not FREEZE_FILE.exists():
        sys.exit("the holdout is scored only after the freeze file exists")
    fold, where = build_items(variant, sets)
    models_by_name = load_models(variant) if stage == "holdout" else {n: m for n, (m, _) in fit_models(variant, fold).items()}
    scored = {name: [container(it, s, where[it["cid"]]) for it, s in zip(fold["val"], model.predict_items(fold["val"]))] for name, model in models_by_name.items()}
    folder = V5_OUT / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(scored, folder / f"{stage}_{variant}.joblib", compress=3)
    print(stage, variant, "scored", {name: len(v) for name, v in scored.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], v5env.variant_arg(sys.argv[2]))
