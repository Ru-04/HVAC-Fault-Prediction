"""Runtime access control for the sealed final-test sets (any set whose name starts with "final_test").

Every Phase-2 data loader calls check_set / check_path. Access is refused unless authorize() has succeeded in THIS process, which needs
(1) experiments/registry/final_freeze.json, with every listed file unchanged, and (2) a lock file written by this very process with
status "scoring". Only experiments/evaluation/final_test.py calls authorize().
Limits (stated, not hidden): this protects the project's own loaders. A script that opens the files with pandas directly is not blocked;
the static scan in tests/test_phase2_leakage.py and the SHA-256 seal cover that case. Operating-system permissions were not changed."""
import hashlib, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEALED_PREFIX = "final_test"
FREEZE = ROOT / "experiments" / "registry" / "final_freeze.json"
_authorized = False

class SealedAccessError(PermissionError):
    pass

def is_sealed_set(name):
    return str(name).strip().lower().startswith(SEALED_PREFIX)

def is_sealed_path(path):
    parts = [p.lower() for p in Path(os.path.abspath(path)).parts]
    return any(p.startswith(SEALED_PREFIX) for p, parent in zip(parts[1:], parts[:-1]) if parent == "fleet_v3")

def check_set(name):
    if is_sealed_set(name) and not _authorized:
        raise SealedAccessError(f"set '{name}' is sealed: only experiments/evaluation/final_test.py may read it, after the freeze")

def check_path(path):
    if is_sealed_path(path) and not _authorized:
        raise SealedAccessError(f"sealed data: {path}")

def verify_hashes(record):
    """List of files in a {relative path: sha256} record that are missing or changed."""
    bad = []
    for rel, h in record.items():
        p = ROOT / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h: bad.append(rel)
    return bad

def authorize(lock_path, freeze_path=None):
    global _authorized
    freeze_path = Path(freeze_path or FREEZE)
    if not freeze_path.exists(): raise SealedAccessError("no freeze file: the sealed sets stay closed")
    frozen = json.loads(freeze_path.read_text())
    bad = verify_hashes(frozen["sha256"])
    if bad: raise SealedAccessError(f"frozen files changed: {bad[:5]}")
    lock_path = Path(lock_path)
    if not lock_path.exists(): raise SealedAccessError("no execution lock")
    lock = json.loads(lock_path.read_text())
    if lock.get("status") != "scoring" or lock.get("pid") != os.getpid(): raise SealedAccessError("lock does not belong to this execution")
    _authorized = True

def revoke():
    global _authorized
    _authorized = False
