# Readiness report for the sealed final tests

Date: 2026-12-21. Branch `improvement/phase2`. All data are synthetic.

**State:** everything listed for this checkpoint is done. **Neither sealed set has been scored.** Nothing has been committed, pushed, merged, published or submitted.

**Before you decide:**

* The overall answer is already fixed: **no model has a demonstrated meaningful advantage.** On development data no model meets the early-warning condition, and all conditions must hold on development *and* on the sealed test. A sealed result can confirm or weaken the other findings; it cannot reverse this.
* Running the tests uses up both sealed sets. After you have seen their results they cannot serve as an untouched test for any later model.

## 1. Completed experiments

| Work | Outcome |
|---|---|
| Variant B evaluations | Complete; same picture as variant A |
| False-alert check in the reporting | Fixed. 0.5 per chiller-month with no tolerance; a model with no alerts fails; the rate now uses scored time (the first version understated it by about 8 %); regression tests added |
| Random Forest and XGBoost class weighting (M7) | Random Forest: unweighted slightly better (lift 0.371 against 0.366) and now selected. XGBoost: weighted better (0.353 against 0.348) |
| Model plus sensor-rule ensemble (M7) | Gain at most 0.011; not kept |
| Training coverage for XGBoost and LSTM (M6) | Differences -0.018 to +0.007; trained models kept |
| Seeds 42/43/44 and three replicate fleets (O1) | Sensor models beat sensor rules by much more than the variation; Random Forest and XGBoost are not separable |
| Known chillers later, unseen chillers, unseen later (O3) | Lift differs by about 0.03 at most. Changed operating conditions are covered by the stress fleet |
| Irregular-schedule data (M2) | Two sets of 8 chillers: one for development, one sealed |
| Cleaning methods with the selected features | No method beats the current one; kept |
| Review of independent decisions (O5) | `decisions_review.md` |
| Why 50 % early warning is not reached | `final_report.md` section 5 |
| LightGBM (O6) | Skipped as instructed |

Experiment by experiment: `experiment_registry.md`. Tables: `model_comparison.md`.

## 2. Remaining blockers

**For the sealed run:** only your approval.

**For the submission** (unchanged by Phase 2, see `docs/submission_prep.md`): the report in your own words; the AI-use note including your ChatGPT use; your reason for the 14-day horizon; whether to include the calendar script; the prompt file; README and document references; building the package when you ask.

## 3. Selected frozen models

Freeze: `experiments/registry/final_freeze.json`, 2026-12-21 15:29:08, 105 files, file SHA-256 `18a7d1eb72b69656c27d8e3e44a4497be76974abfa8b56573b859101c4bb17d0`.

40 frozen candidates per variant: logistic regression, Random Forest, XGBoost and LSTM at 3, 7 and 14 days; nine rules at the same three horizons; the Random Forest plus calendar hybrid at 14 days (diagnostic only). The original Phase-1 models are scored beside them. All use the 53-feature set `F3_historical`; the LSTM sees only the 9 raw sensor signals from it.

| Model | Settings (variant A; B where different) |
|---|---|
| Logistic regression | C 0.01, unweighted |
| Random Forest | 200 trees, depth 10, minimum leaf 200, unweighted |
| XGBoost | A: 600 trees, depth 2, rate 0.1; B: 600 trees, depth 3, rate 0.03; minimum child weight 5, weighted |
| LSTM | 24 h window, 16 units, no dropout, up to 12 epochs, rate 0.003, weighted |

Frozen 14-day alert settings at the 0.5 budget. "Count" and "close" are the rows above threshold needed to open an alert and the hours below it needed to close one. The shares are **pooled development figures used to choose the threshold**, so they are higher than the nested figures in section 4.

| Model (variant A) | Smoothing | Threshold | Count | Close | Early share | False alerts |
|---|---|---|---|---|---|---|
| Logistic regression | 24 h average | 0.509 | 96 | 24 h | 39 % | 0.48 |
| Random Forest | 24 h average | 0.484 | 96 | 24 h | 41 % | 0.42 |
| XGBoost | none | 0.741 | 48 | 24 h | 40 % | 0.47 |
| LSTM | 24 h average | 0.680 | 96 | 48 h | 30 % | 0.50 |
| RF + days since last fault | 24 h average | 0.473 | 16 | 24 h | 48 % | 0.48 |

| Model (variant B) | Smoothing | Threshold | Count | Close | Early share | False alerts |
|---|---|---|---|---|---|---|
| Logistic regression | 24 h average | 0.478 | 96 | 24 h | 39 % | 0.50 |
| Random Forest | 6 h average | 0.460 | 96 | 24 h | 40 % | 0.50 |
| XGBoost | 24 h average | 0.628 | 96 | 48 h | 36 % | 0.50 |
| LSTM | 24 h average | 0.681 | 96 | 24 h | 32 % | 0.50 |
| RF + days since last fault | none | 0.463 | 48 | 48 h | 46 % | 0.48 |

## 4. Development acceptance-criteria results

The six conditions were fixed before the data were generated (`plan.md` section 9, unchanged). The plan does not say which rules count as "simple rules", so two comparisons are shown:

* **Benchmark 1, sensor rules** (best: vibration level). This report reads the registered conditions this way.
* **Benchmark 2, days since the last fault.** Added after development results were seen. It does not replace Benchmark 1.

Conditions: 1 lift, 2 confidence interval, 3 early warning, 4 folds and pilot, 5 stress, 6 calibration and leakage. `F` marks a failed condition.

| Model | Variant | Benchmark 1 fails | Benchmark 2 fails | Early share | False alerts |
|---|---|---|---|---|---|
| Logistic regression | A | F3 | F2, F3, F4 | 34 % | 0.48 |
| Random Forest | A | F3 | F2, F3, F4 | 42 % | 0.47 |
| XGBoost | A | F3 | F2, F3, F4 | 29 % | 0.46 |
| LSTM | A | F3 | F2, F3, F4 | 24 % | 0.45 |
| RF + days since last fault | A | F3 | F3 | 45 % | 0.51 |
| Logistic regression | B | F3 | F2, F3, F4 | 39 % | 0.52 |
| Random Forest | B | F3 | F2, F3, F4 | 30 % | 0.43 |
| XGBoost | B | F3 | F2, F3, F4 | 26 % | 0.46 |
| LSTM | B | F3, F5 | F2, F3, F4, F5 | 27 % | 0.52 |
| RF + days since last fault | B | F3 | F3 | 45 % | 0.51 |

Early share is faults warned at least 7 days ahead. The sensor rule with the best average precision (vibration) reaches 15 %; the days-since-last-fault rule 33 %. Thresholds are chosen on three folds and applied to the fourth, which is why some false-alert rates exceed 0.5.

The hybrid passes most conditions only because simulated faults arrive at regular intervals. With irregular spacing (development side) its average precision is 0.24 with 1.11 false alerts per chiller-month, against 0.64 and 0.32 for Random Forest.

## 5. Leakage-test results

* Planted defects: **15 of 16 detected, 0 false alarms** (rerun after the last changes). The undetected one changes no model input, so there is nothing to detect.
* Full test suite after the final freeze: **105 passed**.
* The days-since-last-fault rule was tested to use only rows at or before the prediction time. In a real plant it needs a complete, prompt log of fault start and clear times; its average precision falls from 0.77 (known the same day) to 0.47 (a week late).
* Details and remaining sources of optimism: `leakage_audit.md`.

## 6. Final-test guard verification

| Check | Result |
|---|---|
| Phase-2 loaders refuse sealed sets, including indirect paths | tested |
| Access opens only after the freeze verifies, for the process holding the run lock | tested |
| Only `final_test.py` can request access; generator refuses to rebuild a sealed set | tested |
| Retry only if nothing was published; deleting the lock does not reopen a finished run | tested |
| Freeze (105 files) and both seals (129 files each) unchanged | verified today |
| The real script's own pre-start checks | passed today; no run started, no data scored |
| Original project files | 162 protected, 0 changed |

The two former exceptions and why one was a real gap (now closed): `decisions_review.md` section 3.

**Limit:** the guard is procedural. A new script that opens the files directly would not be blocked, and operating-system permissions were not changed. The seals show alteration, not reading.

**What has been read from the sealed sets so far:** structural checks when sealing, checksum checks, and the manifests (counts and seeds). No signal statistic, label rate or performance figure.

## 7. Dataset manifests

| | Regular schedule (primary) | Irregular schedule (secondary) |
|---|---|---|
| Folder | `data/fleet_v3/final_test` | `data/fleet_v3/final_test_irregular` |
| Master seed, months | 5001, 18 | 5002, 18 |
| Chillers per load variant | 8 (FIN01-FIN08) | 8 (FIR01-FIR08) |
| Rows per variant | 417,728 | 417,728 |
| Fault events | 81 | 64 |
| Sealed | 2026-12-21 03:46:19 | 2026-12-21 11:49:50 |
| Files | 129 | 129 |
| Dataset digest (SHA-256) | `2f8cb4fbe5614f1ed4a799a816668e3d340b2c9c3e4dd93e120a8b86563853cf` | `ce283050078ddf3fbef38c1b7e1ba1539f4a3ded09ef286a31b7213d5ec09f1f` |
| Manifest SHA-256 | `a7716c2ac631ffbc65f963b184b86e51dd75fae94a973fc9a634c7234898f890` | `4e2056291f93f080424c97af30df40b38508bb5262d66d7c393a793846f2b621` |

| Chiller | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 |
|---|---|---|---|---|---|---|---|---|
| FIN seed | 3928806577 | 3840820532 | 674151701 | 2323637687 | 2813723607 | 1748997252 | 398922638 | 424335855 |
| FIN events | 10 | 11 | 10 | 9 | 10 | 11 | 10 | 10 |
| FIR seed | 4000570099 | 6049170 | 1689435735 | 2564654024 | 1238856444 | 732514181 | 2610353925 | 3430712211 |
| FIR events | 8 | 8 | 4 | 10 | 9 | 9 | 10 | 6 |

The irregular design was recorded before generation (`irregular_preregistration.json`, design SHA-256 `8406614c331c8b5d…`). Only the spacing differs (20 days + a long-tailed gap, capped at 240 days); degradation length (5 to 35 days), severity, fault types and sensor effects are as in the other sets. The test was proposed after development results.

## 8. Rehearsal results

The full pipeline ran on two non-sealed sets (pilot and irregular development) under the real freeze and lock logic.

| Step | Result |
|---|---|
| 1. Failure forced during scoring | Logged; nothing exposed |
| 2. Rerun without a reason | Refused |
| 3. Retry with a failure forced during metrics | Logged; nothing exposed |
| 4. Retry with a reason | Completed, 20 result files |
| 5. Run again afterwards | Refused |
| 6. Independent recomputation | 2408 values, 0 problems |
| Peak memory | 0.96 GB (16.5 GB were free) |
| Report and figure scripts | Run on stand-in copies of the results, without errors |

The numbers matched the earlier separate-fleet scoring exactly. No background jobs are running.

## 9. Expected runtime

**About 1 to 2 hours**, then a few minutes for verification, tables and figures. Scoring takes about 7 minutes and the metrics with 10,000 bootstrap draws about an hour; one rehearsal step ran 2.5 times slower than its twin, cause not found. The computer must stay awake; I will not change its power settings. Disk space is ample (133 GB free).

On approval: `final_test.py` once, then `verify_results.py`, `make_reports.py`, `make_figures.py`. No model, threshold, feature or evaluation change is made for these sets afterwards.

## 10. Material deviations and things to check

1. **XGBoost and LSTM did not train on all 24 chillers.** They used 21, with 3 for early stopping; the LSTM used half of those sequences.
2. **Benchmark reading.** Reading the registered "simple rule" as the sensor rules is mine; please correct it if you meant otherwise. Both comparisons are reported, and no model passes under either.
3. **Re-freeze after the rehearsal.** A table heading said you had adopted that reading. I removed the attribution and froze again. One of 105 files changed (`make_reports.py`, one heading string), which the final run script does not execute. The earlier freeze is kept in `experiments/registry/superseded/`.
4. **The rehearsal could not exercise the real-data branch** (opening the sealed sets). Unit tests cover it. If it failed, it would fail during scoring, before anything is exposed, and could be retried with a logged reason. The rehearsal sets are also no larger than the sealed ones (pilot is smaller).
5. **Changes made after first results:** the false-alert denominator was corrected, Random Forest changed to unweighted by the registered rule, and an earlier decision to headline the calendar comparison was replaced by side-by-side reporting. All event results were recomputed.
6. **Not run:** TCN, a 7-day LSTM window, LightGBM.
7. **Housekeeping:** I moved my own cached copies of the stand-in data to `outputs/exp/cache/aside`. Nothing was deleted from the original project.

## 11. Local backup

`d:/HVAC_phase2_backups/snapshot_02_before_final_test`: Phase-2 code, tests, documents, data, models and results, without the rebuildable cache. Each copy is checked against its source by SHA-256; the file list and hashes are in `MANIFEST.sha256` inside it. It is a copy on the same disk, so it does not protect against disk failure. It includes a file copy of the sealed sets (copied and hashed, not analysed).
