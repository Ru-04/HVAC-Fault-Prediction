"""Run every test suite, each in its own pytest process, and record the counts (passed / failed / skipped; nothing deselected).

    python phase3/src/submission/run_tests.py   ->  phase3/outputs_submission/test_results.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v5"))
import run_tests as V5RUN    # same runner as the V5 work (pytest summary line parsed, failures listed by id)

ROOT = V5RUN.ROOT
SUITES = {"repository tests (Phase 1 and 2)": "tests", "Phase 3 tests": "phase3/tests", "V5 tests": "phase3/tests_v5", "submission-readiness tests": "phase3/tests_submission"}


def main():
    results = {name: V5RUN.run(path) for name, path in SUITES.items()}
    runs = [V5RUN.run_script(p) for p in V5RUN.SMOKE_SCRIPTS]
    results["experiment training smoke scripts (run as scripts)"] = {"path": ", ".join(V5RUN.SMOKE_SCRIPTS), "exit_code": max(r["exit_code"] for r in runs), "counts": {},
        "failed_tests": [r["path"] for r in runs if r["exit_code"]], "skipped": [], "seconds": sum(r["seconds"] for r in runs),
        "summary": f"{sum(r['exit_code'] == 0 for r in runs)} of {len(runs)} scripts ran without error"}
    (ROOT / "phase3" / "outputs_submission" / "test_results.json").write_text(json.dumps(results, indent=1))
    for name, r in results.items():
        print(f"{name}: {r['summary']}  failures: {r['failed_tests']}")


if __name__ == "__main__":
    main()
