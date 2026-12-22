"""Checksum snapshot of everything that existed before Phase 3 (Phase 1 and Phase 2).
   python phase3/src/snapshot.py take      once, at the start
   python phase3/src/snapshot.py verify    any time: reports changed / removed / new files outside phase3/
Sealed test data is recorded by name, size and modification time only; its bytes are never read here
(content hashes for it already exist in the Phase 2 seal files)."""
import hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from phase2 import sealed

OUT = ROOT / "phase3" / "registry" / "baseline_snapshot.json"
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def walk():
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP and not (Path(base) == ROOT and d == "phase3")]
        for f in files:
            yield Path(base) / f


def record(p):
    st = p.stat()
    if sealed.is_sealed_path(p):
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sealed": True}
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return {"size": st.st_size, "sha256": h.hexdigest()}


def current():
    return {p.relative_to(ROOT).as_posix(): record(p) for p in walk()}


def compare(old, new):
    changed = [k for k in old if k in new and any(old[k].get(x) != new[k].get(x) for x in ("size", "sha256", "mtime_ns") if x in old[k])]
    return {"changed": changed, "removed": [k for k in old if k not in new], "new": [k for k in new if k not in old]}


def main(mode):
    if mode == "take":
        if OUT.exists():
            sys.exit(f"refusing to overwrite the baseline snapshot: {OUT}")
        files = current()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"taken_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files}, indent=0))
        print(len(files), "files recorded,", sum(1 for v in files.values() if v.get("sealed")), "sealed (metadata only)")
    else:
        diff = compare(json.loads(OUT.read_text())["files"], current())
        print({k: len(v) for k, v in diff.items()})
        for k, v in diff.items():
            for name in v[:20]:
                print(" ", k, name)
        return diff


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "verify")
