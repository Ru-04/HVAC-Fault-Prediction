"""Redirects every data and output path of the existing pipeline to the EXPERIMENTAL v4 locations. Import this FIRST in any v4 script.
Original data (data/fleet_v3), caches (outputs/exp/cache), Phase 2 out-of-fold files and phase3/outputs are never read or written by v4 runs."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
for p in ("src", "experiments/evaluation", "experiments/training", "phase3/src"):
    if str(ROOT / p) not in sys.path: sys.path.insert(0, str(ROOT / p))
import p3common as C
from phase2 import fleet, fleetio

V4OUT = ROOT / "phase3" / "outputs_v4"
fleetio.FLEET = ROOT / "data" / "fleet_v4_precursor"
fleet.CACHE = V4OUT / "cache_phase2"
C.OUT = V4OUT
C.OOF = V4OUT / "oof_phase2"
import p3run
_orig_scores = C.scores
C.scores = lambda variant, name, h=14: p3run.load(variant, "control__rf") if name == "rf" else _orig_scores(variant, name, h)   # the control forest of the v4 data
assert str(fleetio.FLEET).endswith("fleet_v4_precursor") and "outputs_v4" in str(C.out_dir("x"))
