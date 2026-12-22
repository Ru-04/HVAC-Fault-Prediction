"""Build the private submission archive and its contents manifest. Nothing is uploaded or published by this script.

    python phase3/src/submission/build_archive.py [--dry-run]
      ->  dist/hvac_chiller_submission_original_A.zip
          dist/hvac_chiller_submission_original_A.manifest.csv   (path, bytes, sha256, category); also inside the archive as MANIFEST.csv
          dist/hvac_chiller_submission_original_A.sha256          (SHA-256 of the zip)

Left out: .git, .venv, byte-code, test caches, dist/, every folder named cache* (rebuilt automatically by the scripts), and the raw score containers
phase3/outputs_submission/sealed/scored_*.joblib (the CSV predictions of the same run are included). The earlier clean-up already removed the confidential
assignment text, the data of the rejected V4/V5 experiments and obsolete reports (see docs/cleanup_register.csv).
"""
import argparse
import csv
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIST = ROOT / "dist"
NAME = "hvac_chiller_submission_original_A"
SKIP_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "dist", ".claude", ".ipynb_checkpoints"}
SKIP_PREFIX = ("phase3/outputs_submission/sealed/scored_",)
CATEGORY = [
    ("phase3/outputs_submission/sealed/predictions_", "FINAL-TEST PREDICTIONS (per timestamp, failure probability %)"),
    ("phase3/outputs_submission/sealed/", "final-test results and run log (sealed run, 2026-12-22)"),
    ("phase3/outputs_submission/", "verification outputs (metrics, checks, test results)"),
    ("phase3/models/", "FROZEN MODEL (final forests A/B, alert rules, configuration)"),
    ("README.md", "README"), ("AI_USAGE.md", "AI usage disclosure"), ("report/", "FINAL REPORT"),
    ("phase3/docs/final_test_report.md", "final-test report (full)"),
    ("phase3/docs/", "documentation (Phase 3)"), ("docs/", "documentation (Phase 1 and 2)"),
    ("phase3/src/submission/", "code: submission and verification"), ("phase3/src/", "code: Phase 3"), ("src/", "code: Phase 1 and 2"),
    ("phase3/tests", "tests"), ("tests/", "tests"),
    ("data/fleet_v3/final_test", "DATA: sealed final-test fleets (scored once)"), ("data/fleet_v3/", "DATA: synthetic fleets (development, confirmation)"),
    ("data/", "DATA: single-chiller dataset"), ("config/", "configuration"), ("models/", "Phase 1 models"),
    ("experiments/registry/", "registries (append-only logs of decisions, AI activity)"), ("phase3/registry/", "registries (append-only logs of decisions, AI activity)"),
    ("experiments/", "experiment code and configuration"), ("notebooks/", "notebooks"), ("phase3/notebooks/", "notebooks"),
    ("outputs/", "Phase 1 and 2 results"), ("phase3/outputs", "Phase 3 results (including rejected V4/V5 metrics)"), ("presentation/", "demonstration script"),
    ("requirements", "dependencies"),
]


def category(rel):
    for prefix, label in CATEGORY:
        if rel.startswith(prefix):
            return label
    return "other"


def included():
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        parts = set(rel.split("/")[:-1])
        if parts & SKIP_PARTS or any(x.startswith("cache") for x in parts) or rel.startswith(SKIP_PREFIX):
            continue
        yield rel, p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    entries = []
    for rel, p in included():
        entries.append((rel, p, p.stat().st_size))
    total = sum(e[2] for e in entries)
    print(f"{len(entries)} files, {total / 1e6:,.0f} MB uncompressed")
    by = {}
    for rel, _, size in entries:
        c = category(rel)
        n, s = by.get(c, (0, 0))
        by[c] = (n + 1, s + size)
    for c, (n, s) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"  {s / 1e6:9.1f} MB {n:6d} files  {c}")
    if args.dry_run:
        return
    DIST.mkdir(exist_ok=True)
    rows = []
    for rel, p, size in entries:
        digest = sha256(p)
        rows.append((rel, size, digest, category(rel)))
    manifest_csv = DIST / f"{NAME}.manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256", "category"])
        w.writerows(rows)
    md = ["# Contents manifest", "", f"Archive `{NAME}.zip`: {len(rows)} files, {total / 1e6:,.0f} MB uncompressed. `MANIFEST.csv` lists every file with its size, SHA-256 and category.", "",
          "Primary submission: **Original A**, with Original B reported beside it. Start with `README.md`.", "", "| Category | Files | MB |", "|---|---|---|"]
    md += [f"| {c} | {n} | {s / 1e6:,.1f} |" for c, (n, s) in sorted(by.items(), key=lambda kv: -kv[1][1])]
    md += ["", "## Left out on purpose", "", "- `.git`, `.venv`, byte-code, test caches, `dist/` (tooling, regenerable)",
           "- every folder named `cache*` (feature caches, about 9.5 GB; rebuilt automatically the first time a script needs them; the first rebuild takes several minutes)",
           "- `data/fleet_v4_precursor`, `data/fleet_v5` and the heavy intermediate files of the **rejected** V4/V5 experiments (their reports and metrics are kept and labelled rejected)",
           "- `ML_assignement_v2.docx` (the confidential assignment text) and `phase3/outputs_submission/sealed/scored_*.joblib` (raw score containers; the CSV predictions are included)", "",
           "## Notes", "", "- The sealed final-test sets are included as data because the final-test predictions must be checkable; they were scored once and must not be used to change the model.",
           "- `docs/` and `phase3/docs/` contain internal working notes and earlier reports as supporting history; the owner decides which to submit (see README, \"Read first\").",
           "- `phase3/tests/test_phase3_core.py::test_no_pre_existing_file_changed` compares against a snapshot of the full working tree and cannot pass in a pruned archive; it is expected to fail after extraction (see `phase3/docs/submission_verification.md`).",
           "- Nothing has been uploaded, published or committed.", ""]
    manifest_md = "\n".join(md)
    zpath = DIST / f"{NAME}.zip"
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel, p, _ in entries:
            z.write(p, rel)
        z.write(manifest_csv, "MANIFEST.csv")
        z.writestr("MANIFEST.md", manifest_md)
    (DIST / f"{NAME}.sha256").write_text(f"{sha256(zpath)}  {zpath.name}\n")
    print(f"wrote {zpath.relative_to(ROOT)} ({zpath.stat().st_size / 1e6:,.0f} MB), manifest, sha256")


if __name__ == "__main__":
    sys.exit(main())
