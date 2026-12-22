"""Protected-file inventory for the V5 work.

    python phase3/src/v5/protect.py take      once, before any V5 file is written
    python phase3/src/v5/protect.py verify    compare against the inventory; V5's own files are ignored

Everything that existed before V5 is recorded: the original project, Phase 2/3, and the V4 experiment. Sealed test data is
recorded by name, size and modification time only (its bytes are not read). Files removed on purpose during cleanup are
listed in phase3/outputs_v5/cleanup/deleted_files.txt; they do not count as unauthorised removals. The three registry files may only grow.
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from phase2 import sealed  # noqa: E402

OUT = ROOT / "phase3" / "outputs_v5" / "baseline"
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
V5_PREFIX = ("data/fleet_v5/", "phase3/outputs_v5/", "phase3/src/v5/", "phase3/tests_v5/", "phase3/README_V5.md", "phase3/docs/v5_", "phase3/models/v5")


def digest(path):
    stat = path.stat()
    if sealed.is_sealed_path(path):
        return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sealed": True}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return {"size": stat.st_size, "sha256": h.hexdigest()}


def walk():
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in names:
            path = Path(base) / name
            rel = path.relative_to(ROOT).as_posix()
            if not rel.startswith(V5_PREFIX):
                yield rel, path


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def take():
    target = OUT / "protected_inventory.json"
    if target.exists():
        sys.exit(f"refusing to overwrite {target}")
    OUT.mkdir(parents=True, exist_ok=True)
    files = {rel: digest(p) for rel, p in walk()}
    registry = {name: len((ROOT / "phase3" / "registry" / name).read_text().splitlines())
                for name in ("experiments.jsonl", "decisions.jsonl", "ai_activity.jsonl")}
    state = {"taken_at": time.strftime("%Y-%m-%d %H:%M:%S"), "git_head": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
             "git_status": git("status", "--short").splitlines(), "registry_lines": registry, "files": files}
    target.write_text(json.dumps(state, indent=0))
    print(len(files), "files,", sum(1 for v in files.values() if v.get("sealed")), "sealed (metadata only)")


APPEND_ONLY = ("phase3/registry/experiments.jsonl", "phase3/registry/decisions.jsonl", "phase3/registry/ai_activity.jsonl")


def unchanged_prefix(rel, recorded):
    """An append-only registry still starts with exactly the bytes that were recorded."""
    data = (ROOT / rel).read_bytes()
    return len(data) >= recorded["size"] and hashlib.sha256(data[:recorded["size"]]).hexdigest() == recorded["sha256"]


def verify():
    old = json.loads((OUT / "protected_inventory.json").read_text())["files"]
    now = {rel: digest(p) for rel, p in walk()}
    appended = [rel for rel in APPEND_ONLY if rel in now and now[rel] != old[rel] and unchanged_prefix(rel, old[rel])]
    for rel in appended:
        now[rel] = old[rel]
    authorised = set()
    log = ROOT / "phase3" / "outputs_v5" / "cleanup" / "deleted_files.txt"
    if log.exists():
        authorised = {line.strip() for line in log.read_text().splitlines() if line.strip()}
    changed = [k for k in old if k in now and old[k] != now[k]]
    removed = [k for k in old if k not in now]
    unauthorised = [k for k in removed if k not in authorised and not any(k.startswith(a) for a in authorised if a.endswith("/"))]
    print({"protected": len(old), "changed": len(changed), "removed": len(removed), "removed_unauthorised": len(unauthorised),
           "new_outside_v5": len([k for k in now if k not in old]), "append_only_registries_extended": appended})
    for k in changed[:30]:
        print("  changed", k)
    for k in unauthorised[:30]:
        print("  removed (not in cleanup log)", k)
    sys.exit(1 if changed or unauthorised else 0)


if __name__ == "__main__":
    {"take": take, "verify": verify}[sys.argv[1]]()
