"""Records the irregular-schedule test design (parameters, seeds, set sizes, analysis role) BEFORE the data exist."""
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/registry")); sys.path.insert(0, str(ROOT / "src"))
import reg, generate_fleet as gf
assert not (ROOT / "data/fleet_v3/final_test_irregular").exists(), "data already exist: this is not a pre-registration"
S = gf.RANGES["seeds"]
design = {"schedule_parameters": gf.RANGES["irregular_schedule"],
          "sets": {"final_test_irregular": {"chillers": 8, "months": 18, "condition": "standard", "variants": ["A", "B"], "master_seed": S["master_final_irregular"], "role": "secondary robustness test (sealed)"},
                   "irregular_dev": {"chillers": 8, "months": 18, "condition": "standard", "variants": ["A", "B"], "master_seed": S["master_irregular_dev"], "role": "development-side check and rehearsal"}},
          "proposed_after_development_results": True, "primary_final_test": "final_test (regular schedule), unchanged",
          "rules": "seeds, schedules and equipment are not chosen or changed by model performance; no set is replaced or discarded"}
text = json.dumps(design, sort_keys=True)
design["sha256"] = hashlib.sha256(text.encode()).hexdigest()
(ROOT / "experiments/registry/irregular_preregistration.json").write_text(json.dumps(design, indent=1))
reg.decision("D-040", "M2", "Add a sealed 8-chiller irregular-schedule test (secondary) and an irregular development set; design frozen in irregular_preregistration.json (sha256 " + design["sha256"][:16] + ")",
             "Approved by the project owner after development results showed that regular fault spacing alone predicts onsets (schedule-only AP lift 0.48 regular, 0.13 irregular).")
reg.ai("Owner-approved irregular-schedule design recorded before generation", design["sha256"])
print(design["sha256"])
