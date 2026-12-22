"""Seal the final-test fleet: structural/generator-integrity checks ONLY (no signal/label/performance statistics),
then checksum every file and mark them read-only. Isolation is procedural (enforced by code + test), not physical custody."""
import sys, json, hashlib, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from phase2 import fleetio as fio
base = ROOT / "data/fleet_v3/final_test"
checks = {}
for v in "AB":
    for d in fio.chiller_dirs("final_test", v):
        ph = pd.read_csv(d / "metadata/physics_truth.csv.gz")
        ev = fio.meta(d, "fault_events.csv").sort_values("onset")
        checks[f"{v}/{d.name}"] = {"identity_ok": bool(np.allclose(ph["Power_kW"] * ph["COP"], ph["cooling_kw"], rtol=1e-3)),
            "cooling_le_capacity": bool((ph["cooling_kw"] <= ph["capacity_kw"] * 1.0001).all()),
            "no_lifecycle_overlap": bool((ev.degradation_start.iloc[1:].to_numpy() >= ev.recovery_end.iloc[:-1].to_numpy()).all()),
            "min_onset_gap_days_ge_20": bool((ev.onset.diff().dropna().dt.days >= 20).all()), "events": len(ev), "rows": len(fio.load_raw(d))}
ok = all(all(v for k, v in c.items() if k not in ("events", "rows")) for c in checks.values())
digest, files = hashlib.sha256(), {}
for p in sorted(x for x in base.rglob("*") if x.is_file()):
    h = hashlib.sha256(p.read_bytes()).hexdigest(); files[p.relative_to(ROOT).as_posix()] = h; digest.update(h.encode())
seal = {"sealed": time.strftime("%Y-%m-%d %H:%M:%S"), "structural_checks_passed": ok, "checks": checks, "files": len(files), "dataset_digest_sha256": digest.hexdigest(),
        "file_sha256": files, "isolation": "procedural: read-only attribute + code guard + tests/test_phase2_leakage.py; only experiments/evaluation/final_test.py may read this folder"}
(ROOT / "experiments/registry/final_seal.json").write_text(json.dumps(seal, indent=0))
subprocess.run(["attrib", "+R", str(base / "*"), "/S"], shell=True, check=False)
print("sealed", len(files), "files; structural checks passed:", ok, "digest", digest.hexdigest()[:16])
