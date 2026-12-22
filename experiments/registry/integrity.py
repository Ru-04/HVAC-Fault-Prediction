"""Baseline integrity: `snapshot` records sha256 of every pre-existing project file, `verify` re-checks them.

Protected = everything present when Phase 2 started (branch improvement/phase2 from afb1a65), i.e. all files outside
the additive Phase-2 locations. Phase 2 may only ADD files; any change/removal of a protected file is reported.
"""
import hashlib, json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "experiments" / "registry" / "baseline_hashes.json"
SKIP_DIRS = {".git", ".venv", "__pycache__", ".ipynb_checkpoints"}
NEW_PREFIX = ("experiments/", "docs/improvement/", "outputs/exp/", "data/fleet_v3/", "src/calendar_baseline.py",
              "src/generate_fleet.py", "tests/test_phase2_", "src/phase2/", ".pytest_cache/")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def files():
    for d, dirs, names in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for n in names:
            p = Path(d) / n
            rel = p.relative_to(ROOT).as_posix()
            if not rel.startswith(NEW_PREFIX):
                yield rel, p

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "snapshot":
        snap = {rel: sha(p) for rel, p in files()}
        SNAP.write_text(json.dumps(snap, indent=0, sort_keys=True))
        print("protected files:", len(snap))
    else:
        snap = json.loads(SNAP.read_text())
        now = {rel: sha(p) for rel, p in files()}
        changed = [r for r in snap if r in now and snap[r] != now[r]]
        removed = [r for r in snap if r not in now]
        added = [r for r in now if r not in snap]
        print(f"verified {len(snap)} protected files | changed {len(changed)} | removed {len(removed)} | new-outside-phase2 {len(added)}")
        for r in changed + removed + added: print("  !", r)
        sys.exit(1 if changed or removed else 0)
