"""Run every available test suite in its own pytest process (the V5 tests redirect pipeline paths and must not share a session with the others).

    python phase3/src/v5/run_tests.py   ->  phase3/outputs_v5/test_results.json

Counts are read from pytest's own summary line; failures are listed by test id. Nothing is deselected: a test that cannot run on this machine shows up as failed.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUITES = {"repository tests (Phase 1 and 2)": "tests", "Phase 3 tests": "phase3/tests", "V5 tests": "phase3/tests_v5"}
SMOKE_SCRIPTS = ("experiments/training/test_prep.py", "experiments/training/test_feats.py", "experiments/training/test_fold.py")   # plain scripts, not pytest tests


def run(path):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", path, "-q", "-p", "no:cacheprovider", "--no-header", "-rfEs"], cwd=ROOT, capture_output=True, text=True, env=env, timeout=3600)
    tail = proc.stdout.strip().splitlines()
    summary = next((l for l in reversed(tail) if re.search(r"\b(passed|failed|error|skipped)\b", l) and " in " in l), "")
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected)", summary)}
    return {"path": path, "exit_code": proc.returncode, "summary": summary.strip("= "), "counts": counts, "seconds": round(time.time() - t0),
            "failed_tests": [l.split(" - ")[0].replace("FAILED ", "") for l in tail if l.startswith(("FAILED", "ERROR"))],
            "skipped": [l for l in tail if l.startswith("SKIPPED")]}


def run_script(path):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.time()
    proc = subprocess.run([sys.executable, path], cwd=ROOT, capture_output=True, text=True, env=env, timeout=3600)
    return {"path": path, "exit_code": proc.returncode, "summary": "ran without error" if proc.returncode == 0 else "exited with an error", "counts": {},
            "seconds": round(time.time() - t0), "failed_tests": [] if proc.returncode == 0 else [path], "skipped": []}


def main():
    results = {name: run(path) for name, path in SUITES.items()}
    results["experiment training smoke scripts (run as scripts)"] = {"path": ", ".join(SMOKE_SCRIPTS), "exit_code": 0, "counts": {}, "failed_tests": [], "skipped": [], "seconds": 0, "summary": ""}
    runs = [run_script(path) for path in SMOKE_SCRIPTS]
    smoke = results["experiment training smoke scripts (run as scripts)"]
    smoke.update(exit_code=max(r["exit_code"] for r in runs), failed_tests=[r["path"] for r in runs if r["exit_code"]], seconds=sum(r["seconds"] for r in runs),
                 summary=f"{sum(r['exit_code'] == 0 for r in runs)} of {len(runs)} scripts ran without error")
    (ROOT / "phase3" / "outputs_v5" / "test_results.json").write_text(json.dumps(results, indent=1))
    for name, r in results.items():
        print(f"{name}: {r['summary']}  failures: {r['failed_tests']}")


if __name__ == "__main__":
    main()
