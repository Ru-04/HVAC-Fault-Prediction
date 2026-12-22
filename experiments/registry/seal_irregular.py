"""Seal the irregular-schedule test fleet: structural/generator-integrity checks ONLY (no signal, label-rate or performance
statistics), checksum every file, mark read-only. Reads files directly because the loaders refuse sealed sets."""
import sys, json, hashlib, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import numpy as np, pandas as pd
NAME = "final_test_irregular"
base = ROOT / "data/fleet_v3" / NAME
out = ROOT / "experiments/registry/final_seal_irregular.json"
if out.exists(): sys.exit("already sealed")
checks = {}
for v in "AB":
    for d in sorted((base / f"variant_{v}").iterdir()):
        ph = pd.read_csv(d / "metadata/physics_truth.csv.gz")
        ev = pd.read_csv(d / "metadata/fault_events.csv", parse_dates=["degradation_start", "onset", "fault_end", "recovery_end"]).sort_values("onset")
        checks[f"{v}/{d.name}"] = {"identity_ok": bool(np.allclose(ph["Power_kW"] * ph["COP"], ph["cooling_kw"], rtol=1e-3)),
            "cooling_le_capacity": bool((ph["cooling_kw"] <= ph["capacity_kw"] * 1.0001).all()),
            "no_lifecycle_overlap": bool((ev.degradation_start.iloc[1:].to_numpy() >= ev.recovery_end.iloc[:-1].to_numpy()).all()),
            "min_onset_gap_days_ge_20": bool((ev.onset.diff().dropna().dt.days >= 20).all()), "events": len(ev)}
ok = len(checks) == 16 and all(all(x for k, x in c.items() if k != "events") for c in checks.values())
digest, files = hashlib.sha256(), {}
for p in sorted(x for x in base.rglob("*") if x.is_file()):
    h = hashlib.sha256(p.read_bytes()).hexdigest(); files[p.relative_to(ROOT).as_posix()] = h; digest.update(h.encode())
pre = json.loads((ROOT / "experiments/registry/irregular_preregistration.json").read_text())
man = json.loads((base / "manifest.json").read_text())
assert man["master_seed"] == pre["sets"][NAME]["master_seed"]
seal = {"sealed": time.strftime("%Y-%m-%d %H:%M:%S"), "structural_checks_passed": ok, "checks": checks, "files": len(files),
        "dataset_digest_sha256": digest.hexdigest(), "preregistration_sha256": pre["sha256"], "file_sha256": files,
        "role": "secondary robustness test; proposed after development results"}
out.write_text(json.dumps(seal, indent=0))
subprocess.run(["attrib", "+R", str(base / "*"), "/S"], shell=True, check=False)
print("sealed", len(files), "files; structural checks passed:", ok, "digest", digest.hexdigest()[:16])
