"""Freeze every artefact that the single final evaluation may use (models, pipeline, thresholds, calibrators, hybrid coefficients, selection, rules,
plan, evaluation code). Writes experiments/registry/final_freeze.json with SHA-256 hashes. Run ONCE, after development is finished.
   python experiments/registry/final_freeze.py [--force]  (refuses to overwrite an existing freeze)"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/registry/final_freeze.json"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def files():
    reg = ROOT / "experiments/registry"
    out = [ROOT / "docs/improvement/plan.md"]
    out += [reg / n for n in ("selection.json", "final_seal.json", "final_seal_irregular.json", "irregular_preregistration.json",
                              "frozen_candidates_A.json", "frozen_candidates_B.json", "freeze_points.py")]
    out += [ROOT / "outputs/exp/metrics/horizon_perfold_A.csv", ROOT / "outputs/exp/metrics/horizon_perfold_B.csv",
            ROOT / "experiments/configs/fleet_ranges.json"]
    for v in "AB": out += sorted((ROOT / "outputs/exp/models" / v).glob("*"))                      # candidate models and pipeline
    out += sorted((ROOT / "src/phase2").glob("*.py")) + [ROOT / "src/generate_fleet.py", ROOT / "src/calendar_baseline.py"]
    out += [ROOT / f"experiments/evaluation/{n}.py" for n in ("score_set", "final_test", "verify_results", "make_reports")]
    out += [ROOT / "experiments/training/matrix.py", ROOT / "experiments/training/train_final.py"]
    # the ORIGINAL approaches that are scored beside the candidates: code, configuration and models
    out += [ROOT / f"src/{n}.py" for n in ("evaluation", "features", "preprocessing", "modeling", "dataset", "generate_data")]
    out += sorted((ROOT / "config").glob("*.json"))
    out += [ROOT / f"models/{m}" for m in ("frozen.json", "preprocessing.joblib", "rf_all.joblib", "xgb_all.json", "lstm_all.keras", "lstm_all_scaler.joblib")]
    return out

def environment():
    import platform
    from importlib import metadata
    return {"python": platform.python_version(), **{n: metadata.version(n) for n in ("numpy", "pandas", "scikit-learn", "xgboost", "tensorflow", "keras", "joblib")}}

if __name__ == "__main__":
    if OUT.exists() and "--force" not in sys.argv: sys.exit("final_freeze.json already exists: the freeze is not repeated")
    miss = [f for f in files() if not f.exists()]
    if miss: sys.exit(f"missing artefacts: {miss}")
    rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": "No file listed here may change before the single final evaluation.", "environment": environment(),
           "sha256": {str(f.relative_to(ROOT)).replace("\\", "/"): sha(f) for f in files()}}
    OUT.write_text(json.dumps(rec, indent=1)); print("frozen", len(rec["sha256"]), "files")
