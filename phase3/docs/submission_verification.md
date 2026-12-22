# Submission verification

Produced by `phase3/src/submission/verify_submission.py` (2026-12-23 02:01). Every row is a check that was run; nothing is typed in by hand. FAIL (known, documented) = failure explained in the text below. NOT RUN = could not be run here.

**Summary: 27 PASS, 2 FAIL, 6 INFO, 1 NOT RUN.**

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | frozen candidate identical to its hash manifest and to the pre-V5 baseline (24 files) | **PASS** | files_checked: 24; changed_vs_manifest: 0; changed_vs_baseline_before_v5: 0; missing: 0 |
| 2 | final model files named in the manifest (sha256 prefix) | **INFO** | {"phase3/models/final_rf_A.joblib": "326d3b3af139f1ba", "phase3/models/final_rf_B.joblib": "d0e4f9365f0f95d7"} |
| 3 | sealed final test scored exactly once, no failure, no retry | **PASS** | real starts=1, failures=0, events=['started', 'scores_saved', 'finished'] |
| 4 | owner approval file present | **PASS** | phase3/outputs_submission/sealed/OWNER_APPROVAL.txt |
| 5 | prediction file predictions_final_test_A.csv.gz | **PASS** | 396,288 rows, 8 chillers, 365,189 scored rows; columns as documented=True; percent = 100 x score=True; a missing score only where scored=0=True; one row per timestamp=True |
| 6 | prediction file predictions_final_test_irregular_A.csv.gz | **PASS** | 396,288 rows, 8 chillers, 368,601 scored rows; columns as documented=True; percent = 100 x score=True; a missing score only where scored=0=True; one row per timestamp=True |
| 7 | prediction file predictions_final_test_B.csv.gz | **PASS** | 396,288 rows, 8 chillers, 365,189 scored rows; columns as documented=True; percent = 100 x score=True; a missing score only where scored=0=True; one row per timestamp=True |
| 8 | prediction file predictions_final_test_irregular_B.csv.gz | **PASS** | 396,288 rows, 8 chillers, 368,601 scored rows; columns as documented=True; percent = 100 x score=True; a missing score only where scored=0=True; one row per timestamp=True |
| 9 | prediction file sha256 (recorded; compare with MANIFEST.csv) | **INFO** | {"predictions_final_test_A.csv.gz": "8226c5b7f561f1c4", "predictions_final_test_irregular_A.csv.gz": "34b522616bb1eadb", "predictions_final_test_B.csv.gz": "42681d88a4fff04d", "predictions_final_test_irregular_B.csv.gz": "69aa3a8aa43d160b"} |
| 10 | final-test metrics recomputed from the prediction files equal the saved result tables (A, B; regular, irregular, pooled) | **PASS** | largest absolute difference 1.11e-16 |
| 11 | original assignment: average precision recomputed from outputs/predictions/test_predictions.csv equals the reported values | **PASS** | recomputed {'LSTM': 0.635, 'Random Forest': 0.562, 'XGBoost': 0.527}; differences: {}; percent column = 100 x score: True |
| 12 | final two-page report present and at most 2 pages | **NOT RUN** | report/final_report.pdf has not been supplied yet (the owner's own report) |
| 13 | no hard-coded credentials or environment files | **PASS** | 1104 text files scanned for 8 credential patterns: 0 findings; environment files: [] |
| 14 | network libraries imported by project code | **PASS** | 0 imports |
| 15 | unsafe calls (eval/exec/pickle.load/os.system/shell=True) in project code | **INFO** | 24 calls, e.g. ['__import__', 'compile', 'exec', 'subprocess.Popen', 'subprocess.run', 'subprocess.run shell=True']; subprocess calls use argument lists; joblib loads of project-local files: 50 |
| 16 | known-vulnerability scan of the pinned dependencies (pip-audit run separately; result recorded in dependency_audit.txt) | **INFO** | Found 1 known vulnerability in 1 package - pillow 13.0.0 (CVE-2026-137940, no fixed version listed); pins are frozen and unchanged |
| 17 | installed packages equal the pins in requirements.txt | **PASS** | 13 pins; mismatches=[]; not installed=[]; python 3.12.10 |
| 18 | dependency versions recorded | **PASS** | requirements.txt (13 direct pins, all with ==) and requirements-lock.txt (139 lines) |
| 19 | README covers setup, data generation, evaluation, predictions, tests, versions and the known failure | **PASS** | README.md; missing: [] |
| 20 | files named in README.md exist in the working tree | **PASS** | 46 paths found; missing: []; archive-only and not present: ['report/final_report.pdf'] |
| 21 | files named in AI_USAGE.md exist in the working tree | **PASS** | 5 paths found; missing: []; archive-only and not present: [] |
| 22 | every Python file parses | **PASS** | 198 files; syntax errors: [] |
| 23 | core libraries import (the Random Forest path needs no TensorFlow) | **PASS** | ok |
| 24 | pip check (installed packages have compatible dependencies) | **PASS** | No broken requirements found. |
| 25 | generator reproduces the saved pilot fleet (src/generate_fleet.py --set pilot --n 6 --months 12; uncompressed content compared) | **PASS** | 12 of 12 chiller files identical |
| 26 | protected-file inventory taken before V5: no unauthorised change or removal | **PASS** | {'protected': 5595, 'changed': 4, 'removed': 908, 'removed_unauthorised': 0, 'new_outside_v5': 121, 'append_only_registries_extended': ['phase3/registry/experiments.jsonl', 'phase3/registry/decisions.jsonl', 'phase3/registry/ai_activity.jsonl']} / changed: ['.gitignore', 'README.md', 'outputs/exp/cache/clean_pilot_A_P0.joblib', 'phase3/tests/test_phase3_core.py']; unexpected: []; allowed changes: {'.gitignore': 'exte |
| 27 | snapshot taken before Phase 3 (Phase 1 and 2 files): every removal is in the authorised log, every change is an allowed one | **PASS** | removed without authorisation: 0; unexpected changes: []. The older test phase3/tests::test_no_pre_existing_file_changed does not know the allowed README change and reports it as a failure |
| 28 | Phase 2 integrity check: every removed file is in the authorised-removal log, every change is allowed | **PASS** | verified 162 protected files / changed 2 / removed 11 / new-outside-phase2 1996 / removed files not in the authorised log: []. The tool itself exits 1 because it knows nothing about authorised removals |
| 29 | tracked files changed relative to the last commit (expected: README.md only, then committed) | **INFO** | 1056 modified/deleted tracked files; first: ['M  .gitignore', 'A  AI_USAGE.md', 'M  README.md', 'D  docs/G2_review.md', 'D  docs/G2_review_v1.md', 'D  docs/G3_verification.md'] |
| 30 | discarded V4/V5 experiments are recorded as rejected and not presented as the selected model | **PASS** | v5_report/decision D21 rejection recorded=True; selected-claims in README=False |
| 31 | TensorFlow LSTM save/load test in a compatible environment (Linux container) | **INFO** | TensorFlow compatibility check of tests/test_environment.py::test_keras_lstm_fit_save_load, 2026-12-23

Result: PASSED in a Linux container (python:3.12-slim, Python 3.12.15, Docker on WSL2, CPU only).
The same test fails on the Windows development PC because Windows Smart App Control blocks TensorFlow's unsigned files; no security setting was changed or disabled, and the test was not edited or skipped.

Installed wi |
| 32 | tests: repository tests (Phase 1 and 2) | **FAIL (known, documented)** | 1 failed, 104 passed in 185.05s (0:03:05); failed: ['tests/test_environment.py::test_keras_lstm_fit_save_load'] |
| 33 | tests: Phase 3 tests | **FAIL (known, documented)** | 1 failed, 25 passed in 66.85s (0:01:06); failed: ['phase3/tests/test_phase3_core.py::test_no_pre_existing_file_changed'] |
| 34 | tests: V5 tests | **PASS** | 13 passed, 6 skipped in 9.04s; failed: [] |
| 35 | tests: submission-readiness tests | **PASS** | 16 passed, 2 skipped in 39.93s; failed: [] |
| 36 | tests: experiment training smoke scripts (run as scripts) | **PASS** | 3 of 3 scripts ran without error; failed: [] |

## Notes on the checks

Results are PASS, FAIL, SKIPPED or NOT RUN. A check that was not executed is not reported as passed.

### Test failures and skips

1. **`tests/test_environment.py::test_keras_lstm_fit_save_load` fails on the Windows development PC** and in a fresh Windows environment built from `requirements.txt`. Windows Smart App Control, in enforcement mode, refuses to load TensorFlow's unsigned compiled modules (`phase3/outputs_submission/tensorflow_environment.json`). No security setting was changed, and the test was not edited, skipped or deleted.
2. **The same test passes in a Linux container** with the pinned versions (TensorFlow 2.22.0, Keras 3.16.0): installation, import, fit, save and load all succeed and the reloaded model gives identical predictions (`phase3/outputs_submission/tensorflow_docker_result.txt`; the check script is `phase3/src/submission/tf_container_check.py`). The Random Forest pipeline does not import TensorFlow or Keras; the sealed scoring ran with both imports blocked.
3. **`phase3/tests/test_phase3_core.py::test_no_pre_existing_file_changed` fails.** It compares every file that existed before Phase 3 with a snapshot and allows only removals listed in the authorised log. The owner rewrote `README.md` after that snapshot, and the final clean-up extended `.gitignore`; a regenerable cache file (`outputs/exp/cache/clean_pilot_A_P0.joblib`) was also rebuilt when the tests ran. The test reports all three as changed. `verify_submission.py` repeats the comparison with these three allowed (README.md, .gitignore, the cache) and finds no other change and no unlisted removal. The test file is protected and was not edited.
4. **Skips:** six tests in `phase3/tests_v5` need the data of the rejected V5 experiment, which was removed in the clean-up (`docs/cleanup_register.csv`); `test_sealed_runner_refuses_without_owner_approval` is skipped because the approval file now exists (`test_sealed_runner_refuses_a_second_real_run` covers the other case); `test_final_report_is_two_pages_or_less` is skipped because `report/final_report.pdf` has not been added yet.
5. The older tools `phase3/src/v5/protect.py` and `experiments/registry/integrity.py` describe the state before the final clean-up. They report the authorised removals and the README change; `verify_submission.py` checks that each of those is in the authorised log.

### Dependency scan

`pip-audit` (run from a separate temporary environment against `requirements-lock.txt`; only package names and versions were sent) found **one known vulnerability: pillow 13.0.0, CVE-2026-137940, no fixed version listed** (`phase3/outputs_submission/dependency_audit.txt`). Pillow is installed as a dependency of matplotlib and is used here only to save the project's own figures. The pins were not changed because `requirements.txt` and `requirements-lock.txt` are part of the frozen candidate.

### Fresh environment

A new virtual environment was built from `requirements.txt` (all 138 wheels were downloaded in advance and checked against their PyPI hashes, then installed offline). `pip check` reported no broken requirements, the direct pins match, and 120 tests of `tests/` and `phase3/tests_submission` passed with the one TensorFlow failure above and 2 skips. Compared with `requirements-lock.txt`, the fresh environment has Pygments 2.21.1 instead of 2.21.0 and does not install narwhals, which the lock file lists.

### Reproducibility

- The clean extraction of the earlier archive rebuilt every cache and recomputed the development and confirmation metrics of the frozen forest; all eight variant-A result tables were identical to the saved ones. That run was not repeated after the final clean-up; the clean-up removed only caches, rejected-experiment data and documents. The final archive was extracted again and tested (see the extraction test note next to the archive).
- Final-test metrics were recomputed from the saved prediction files and match the result tables to 1e-16. The original assignment's test predictions reproduce the reported average precision.
- A regenerated pilot fleet had the same content as the saved one in all 12 files. The sealed fleets were not regenerated or reopened.

### Not done

- `report/final_report.pdf` (the owner's two-page report) was not found in the project, in Downloads or in Drive, so the report checks are NOT RUN.
- The GitHub repository was public at the time of checking, so nothing was pushed (see the handover).

