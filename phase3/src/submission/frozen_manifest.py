"""Hash manifest of the frozen Original candidate (Original A is the primary submission candidate, B is reported beside it).

    python phase3/src/submission/frozen_manifest.py write    record the hashes (refuses to overwrite an existing manifest)
    python phase3/src/submission/frozen_manifest.py verify   compare the files with the manifest AND with the baseline inventory taken before V5

The manifest lists everything that defines the candidate: the two forests, the alert rules, the configuration, the feature and training code, the original
generator, the dependency lists, and the Phase 2 selection record that fixes the forest hyperparameters. Nothing is changed by this script.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "phase3" / "outputs_submission" / "frozen_candidate_manifest.json"
BASELINE = ROOT / "phase3" / "outputs_v5" / "baseline" / "protected_inventory.json"

CANDIDATE = [
    "phase3/models/final_rf_A.joblib", "phase3/models/final_rf_B.joblib",
    "phase3/models/final_alert_rule_A.json", "phase3/models/final_alert_rule_B.json", "phase3/models/final_config.json",
    "phase3/src/final_rf.py", "phase3/src/p3features.py", "phase3/src/p3run.py", "phase3/src/p3common.py", "phase3/src/p3long.py", "phase3/src/p16_alerts.py",
    "src/generate_fleet.py", "src/phase2/feats.py", "src/phase2/models.py", "src/phase2/alerts.py", "src/phase2/fleet.py", "src/phase2/fleetio.py", "src/phase2/sealed.py",
    "experiments/registry/selection.json", "experiments/registry/final_freeze.json", "experiments/registry/final_seal.json", "experiments/registry/final_seal_irregular.json",
    "requirements.txt", "requirements-lock.txt",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def current():
    return {rel: sha256(ROOT / rel) for rel in CANDIDATE if (ROOT / rel).exists()}, [rel for rel in CANDIDATE if not (ROOT / rel).exists()]


def write():
    if MANIFEST.exists():
        sys.exit("manifest exists; it is a record and is not overwritten")
    hashes, missing = current()
    inv = json.loads(BASELINE.read_text())
    MANIFEST.write_text(json.dumps({"purpose": "frozen Original candidate (A primary, B reported beside it)", "git_head": inv["git_head"], "files": hashes, "missing": missing}, indent=1))
    print("written", len(hashes), "files; missing:", missing)


def verify():
    saved = json.loads(MANIFEST.read_text())
    inv = json.loads(BASELINE.read_text())["files"]
    now, missing = current()
    changed_vs_manifest = [k for k, v in saved["files"].items() if now.get(k) != v]
    changed_vs_baseline = [k for k in saved["files"] if k in inv and isinstance(inv[k], dict) and inv[k].get("sha256") not in (None, now.get(k))]
    result = {"files_checked": len(saved["files"]), "changed_vs_manifest": changed_vs_manifest, "changed_vs_baseline_before_v5": changed_vs_baseline, "missing": missing}
    print(json.dumps(result, indent=1))
    sys.exit(0 if not changed_vs_manifest and not changed_vs_baseline and not missing else 1)


if __name__ == "__main__":
    {"write": write, "verify": verify}[sys.argv[1]]()
