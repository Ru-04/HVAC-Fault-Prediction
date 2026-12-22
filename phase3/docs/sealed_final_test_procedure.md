# Sealed final-test evaluation: procedure and record

**Record (2026-12-22).** The project owner approved one scoring run in writing (`phase3/outputs_submission/sealed/OWNER_APPROVAL.txt`). The runner scored the sealed sets exactly once (19:01 to 19:08, no failure, no rerun; log in `phase3/outputs_submission/sealed/attempts.jsonl`). Results are in `phase3/docs/final_test_report.md`. The sections below describe the procedure that was fixed before the run; the text was not changed afterwards except for tense and for the notes marked "After the run".

## 1. What is sealed

| Set | Schedule | Folder | Seal record |
|---|---|---|---|
| `final_test` | regular maintenance schedule (primary) | `data/fleet_v3/final_test/` | `experiments/registry/final_seal.json` |
| `final_test_irregular` | irregular schedule (secondary: robustness) | `data/fleet_v3/final_test_irregular/` | `experiments/registry/final_seal_irregular.json` |

Each set exists in variant A and variant B. Seals hold the SHA-256 of every file (129 files for `final_test`), written before any model was scored.

## 2. What is evaluated (and nothing else)

The frozen Original candidate, exactly as recorded in `phase3/outputs_submission/frozen_candidate_manifest.json` (SHA-256 of the manifest file: `98db35a14e3f3260ca4c0aa3357df0a8e516bded8b76533409affc284cea9d5e`; 24 files, verified unchanged against the inventory taken before V5).

| | Variant A (primary candidate) | Variant B (reported beside it) |
|---|---|---|
| Forest | `phase3/models/final_rf_A.joblib` (SHA-256 starts `326d3b3af139f1ba`) | `final_rf_B.joblib` (`d0e4f9365f0f95d7`) |
| Features | 53 base + 39 degradation features (92 columns) | same |
| Model | Random Forest, 200 trees, depth 10, minimum leaf 200, √features, no class weights, seed 42 | same |
| Alert rule | threshold 0.4571, 48 consecutive 15-minute rows, close after 48 h below, expiry 7 days, no smoothing | threshold 0.4640, same other settings |

The forest is **loaded and applied**. It is not refitted, tuned, recalibrated or replaced. `phase3/src/final_rf.py fit-predict` is **never** used for this step because it would overwrite the saved forest and rule.

## 3. Pre-declared reporting (so no number is chosen after seeing results)

* A and B are reported in separate tables, and `final_test` (regular) and `final_test_irregular` are reported separately and pooled. Every run row is kept, including weak ones.
* Window level: accuracy, precision, recall, F1, F2, specificity, average precision (PR-AUC), ROC-AUC, confusion matrix, prevalence (no-skill average precision).
* Alert level: fault detection, share warned 7+ days ahead, alert precision, false alerts per chiller-month, share of time in alert, mean and median lead time of detected faults, per chiller; the events file carries the fault type for a per-type breakdown.
* Uncertainty: 95 % intervals from resampling whole chillers (rows of one chiller are not independent). With few chillers and faults the intervals are wide and are printed next to every rate.
* Targets stated by the owner (accuracy > 80 %, precision > 75 %, F1 > 60 %, detection > 95 % in A and > 85 % in B, false alerts ≤ 0.5 per chiller-month, average precision no worse than the Original development value) are reported as "met / not met" for each set. They are targets, not conditions this procedure can change.
* Comparison reference: Original development out-of-fold results (`phase3/outputs_submission/results_tables.md`) and the seven confirmation fleets (already looked at, so only context).
* Whatever the result, it is reported as measured. The candidate is not changed afterwards on the basis of it.

## 4. What the runner does (`phase3/src/submission/sealed_final_eval.py --approved`)

Before any sealed file is read, every precondition is checked and any failure stops the run:

1. `phase3/outputs_submission/sealed/OWNER_APPROVAL.txt` exists and names both sealed sets (section 7).
2. The 24 frozen-candidate files match the manifest, and the three files that define each variant's forest and rule match again inside the scoring code.
3. No earlier real run has published results. A failed attempt may be repeated only with `--retry "reason"`; every attempt is logged in `phase3/outputs_submission/sealed/attempts.jsonl`.
4. The project's own gate (`src/phase2/sealed.py`) is opened for this process only, with an execution lock; it verifies `experiments/registry/final_freeze.json`. Then the sealed files are checked against their SHA-256 seals (this is the first time their bytes are read).

Then, in two steps so that a failure can be told from an exposure:

* **Step 1, scoring:** load each frozen forest, build the features for each chiller (reference values come from the 24 development chillers, as for every other fleet), score, apply the frozen alert rule, and write one prediction file per set and variant with a row for **every 15-minute timestamp**: `timestamp, set, variant, chiller, label_14d, fault, scored, score, failure_probability_percent, alert_open, new_alert`. No metric is computed in this step.
* **Step 2, metrics:** compute everything in section 3 from the saved scores and write the tables to `phase3/outputs_submission/sealed/`.

**Rehearsal (done):** the same code ran on `pilot` and `irregular_dev` (not sealed; looked at in Phase 2). Its metrics for `irregular_dev` equal, to 12 decimals, those of the independent confirmation report, and the prediction file has the required columns (`phase3/outputs_submission/rehearsal/`). Run it again with `python phase3/src/submission/sealed_final_eval.py --rehearsal`.

## 5. Limits that remain

* The gate protects the project's own loaders only; a script that opens the sealed files directly is not blocked (Windows permissions were not changed, and none will be). `tests` scan the code for that. The approval file is a procedural safeguard, not a technical one.
* The sealed fleets come from the same simulator as every other set. A good result would show generalisation to new simulated chillers, not to real ones.
* Early-warning and detection rates rest on a few dozen faults per set; one fault is worth a percentage point or more.
* After the run the sealed sets can no longer serve as untouched test data for any later model.
* The older Phase 2 script `experiments/evaluation/final_test.py` (40 frozen Phase 2 candidates plus the Phase 1 models) is **not** part of this request. It would also score the Phase 1 LSTM, which cannot be loaded on the Windows development PC (TensorFlow is blocked there, see `phase3/docs/submission_verification.md`), and running it afterwards on the same sets would not be an untouched test.

## 6. After the run

1. The frozen candidate was verified unchanged (`frozen_manifest.py verify`, 24 files) and the sealed data files were not modified.
2. The results, with intervals and the list of targets met and not met, were written to `phase3/docs/final_test_report.md`; the prediction files are in `phase3/outputs_submission/sealed/`.
3. The numbers come from one run of a frozen model on sets that were never used for any choice. The evaluation cannot be repeated: the runner refuses a second real run, and the sealed sets are no longer untouched test data.

## 7. Approval record

The approval file `phase3/outputs_submission/sealed/OWNER_APPROVAL.txt` was written on 2026-12-22 from the owner's written authorisation. It names both sealed sets and the manifest SHA-256 `98db35a14e3f3260ca4c0aa3357df0a8e516bded8b76533409affc284cea9d5e`.
