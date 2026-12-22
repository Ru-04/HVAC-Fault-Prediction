"""Points every data and output path of the existing pipeline at the V5 locations. Import this first in every V5 script.

Original data (data/fleet_v3), V4 data, their caches and out-of-fold files, and phase3/outputs are never read or written by V5 runs.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for sub in ("src", "experiments/evaluation", "experiments/training", "phase3/src"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import p3common as C
from phase2 import fleet, fleetio

V5_DATA = ROOT / "data" / "fleet_v5"
V5_OUT = ROOT / "phase3" / "outputs_v5"

fleetio.FLEET = V5_DATA
fleet.CACHE = V5_OUT / "cache_phase2"
C.OUT = V5_OUT
C.OOF = V5_OUT / "oof_phase2"

import importlib.util

import p3run
import features_v5

# V4's per-event alert evaluation is reused unchanged (it only reads the pipeline modules above); loaded by path to avoid name clashes between the v4 and v5 folders
_spec = importlib.util.spec_from_file_location("v4_evalkit", ROOT / "phase3" / "src" / "v4" / "evalkit.py")
evalkit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evalkit)

# the control forest of the V5 data lives in the V5 out-of-fold folder, not in the Phase 2 files
_original_scores = C.scores
C.scores = lambda variant, name, h=14: p3run.load(variant, "control__rf") if name == "rf" else _original_scores(variant, name, h)
_original_groups = p3run.feature_groups


def feature_groups(fold):
    groups = _original_groups(fold)
    groups["v5"] = [c for c in fold["train"].columns if c.startswith("v_")]
    return groups


p3run.feature_groups = feature_groups
# development folds carry the V5 candidate features next to the existing extras
p3run.folds_with_extras = features_v5.folds_with_extras

assert fleetio.FLEET.name == "fleet_v5" and C.OUT == V5_OUT


def variant_arg(value):
    """Command-line variant: only the two load variants exist; the value ends up in file names, so nothing else is accepted."""
    if value not in ("A", "B"):
        raise SystemExit(f"variant must be A or B, not {value!r}")
    return value
