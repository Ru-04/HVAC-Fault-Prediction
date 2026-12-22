# Review of training deviations and independently made decisions

For the project owner. These are choices the AI made during Phase 2 without asking first. Nothing here counts as approved until you have reviewed it.

## 1. XGBoost and LSTM training coverage (decision M6)

| Question | XGBoost | LSTM |
|---|---|---|
| What was fitted on | 21 of the 24 development chillers (in each fold: 15 of the 18 training chillers) | A random 50 % of the hourly sequences of those same 21 chillers |
| What the other 3 chillers did | Early stopping: the number of trees is the round with the best average precision on them | Early stopping: training ends after 3 epochs without improvement in validation loss; every second sequence of the 3 is used |
| Which 3 | The last three training chiller IDs in sorted order (`DEV22`–`DEV24` for the final models). Not random; the chillers are drawn independently by the simulator, so the ID carries no information | Same |
| Plan said | Early stopping on an inner chiller hold-out (as done). The plan did **not** say the final models would be refitted on all 24, and they were not | The plan said nothing about subsampling; the 50 % sample was a compute shortcut |
| Reproducible | Yes (seed 42) | The sample is reproducible (NumPy generator, seed 42). TensorFlow training is not guaranteed bit-identical; see the seed results |
| Representative | — | Positive share 29.1–30.3 % in the sample against 29.2–30.1 % in full; each chiller contributes 48–52 % of its sequences (`coverage_sample_A.csv`) |
| Leakage | None: the 3 chillers are training chillers, never the fold's validation or any test chiller | Same |
| Possible bias | Slightly less data than Random Forest and logistic regression, which use all 24 | Same, more so |

The `n_train` figure in the XGBoost training logs includes the three early-stopping chillers, so it overstates the rows the trees were fitted on.

**Controlled comparison (development folds, variant A, 14 days, `coverage_A.csv`).** Fold-mean lift: XGBoost 0.353 registered, 0.360 refitted on all chillers. LSTM 0.290 registered, 0.272 with all sequences, 0.295 with all chillers and all sequences. The differences (−0.018 to +0.007) are smaller than the spread between folds. More coverage does not materially help, so the trained candidates are kept.

**Computation.** All sequences roughly doubles the LSTM fit time (about 8 s to 13 s per fold here); the sample was not needed in hindsight.

**LSTM inputs.** The selected feature set holds no physical or residual columns, so the LSTM sees only the 9 raw sensor signals.

## 2. Other independent decisions

| Decision | What was done and why | What could be wrong with it | Checked now |
|---|---|---|---|
| Protected-file selection | 162 files present when Phase 2 started: everything outside `.git`, `.venv` and caches (57 outputs, 27 data, 20 source, 18 docs, 17 models, 9 tests and the rest, including the docx, `dist/` and `submission_prep.md`). Phase 2 may only add files | A file excluded by directory name would be unprotected (`.git`, `.venv`, `__pycache__`, notebook checkpoints) | `integrity.py verify`, result in the readiness report |
| Read-only reuse of original code | Phase 2 imports `dataset`, `evaluation`, `features`, `preprocessing`, `modeling`, `generate_data` and changes none of them | A later change to them would change Phase-2 results silently | These files are now part of the freeze |
| Training-data subsampling | Trees and LR train on every 4th row; LSTM as above | Fewer effective rows | Section 1 |
| Sigmoid calibration | Chosen over isotonic: nested Brier score is lower or equal for every model | Sigmoid cannot fix a non-monotonic miscalibration | Calibration table in `model_comparison.md` |
| Cleaning method P0 kept | No alternative reduced damage without lowering downstream lift | The first comparison used feature sets other than the selected one | Repeated with the selected set (`preprocessing_report.md`) |
| Variant B feature set | B reuses F3_historical. It is also what the registered rule picks on B's own comparison (smallest set within 0.01 of the best, F6 at 0.346 against F3 at 0.338) | B was not given its own preprocessing comparison | Rule re-applied |
| Reduced bootstrap computation | 10,000 draws as registered, but on every 4th row, with average precision computed from pre-sorted scores | Subsampling rows could shift the interval | Compared with all rows: no material difference (section 4) |
| Calendar rule in the benchmark | Decision D-030 made the calendar-inclusive comparison the headline after development results | The plan does not list which rules are "simple rules" | Both comparisons are now reported side by side and neither replaces the other |
| Cross-experiments skipped | Decision D-033 | Temporal and equipment generalisation were not separated | Now run (`generalisation_A.csv`, `generalisation_B.csv`) |
| False-alert denominator | The first implementation divided by all rows, not by *scored time* as the plan says, which understated the rate by about 8 % | — | Corrected (scored time), calendar-time figure shown beside it, all event results recomputed |
| Stress reference | Development lift primary, pilot shown separately (your decision O2) | — | — |

## 3. The sealed-set guard and the two exceptions

The earlier guard was only a text search: it failed a test if a source file contained the words `final_test`. Two kinds of file were exempted:

1. **`score_set.py`** named the set in order to *refuse* it on the command line. But its `run()` function, called from Python, had no check, and the data loaders had none either. That was a real gap: a script could have scored the sealed set before the freeze without failing anything.
2. **The two report scripts** name the result files of the single final run. They load no chiller data, and a test asserts that they use no data loader.

**Fixed.** `src/phase2/sealed.py` now makes every Phase-2 loader refuse any set whose name starts with `final_test`, including indirect paths. Access opens only inside the process that holds the execution lock, after the freeze hashes verify, and only `final_test.py` calls it. `score_set.run()` also refuses directly. `tests/test_phase2_guard.py` covers each case without reading sealed data.

**What the guard does not do.** It cannot stop a new script from opening the files with pandas directly, and operating-system permissions were not changed. The SHA-256 seal shows whether files were altered, not whether they were read. Isolation is therefore procedural, not physical.

**Sealed-data reads so far.** The structural checks at sealing time (power × COP identity, capacity limit, lifecycle overlap, onset spacing, event and row counts) and the checksum test. No signal, label-rate or performance statistic has been computed.

## 4. Bootstrap check

10,000 chiller draws, variant A, 14 days, AP(Random Forest) minus AP(rule) (`bootstrap_stride.csv`):

| Rule | Rows used | Difference | 90 % interval |
|---|---|---|---|
| vibration | every 4th | 0.196 | 0.153 to 0.238 |
| vibration | all | 0.197 | 0.153 to 0.238 |
| days since last fault | every 4th | −0.115 | −0.154 to −0.077 |
| days since last fault | all | −0.115 | −0.154 to −0.076 |

The shortcut changes interval ends by less than 0.001 and no conclusion.
