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
